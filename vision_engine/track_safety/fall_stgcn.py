"""Aspect-preserving skeleton preprocessing and lightweight ST-GCN fall classifier."""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import savgol_filter

from vision_engine.track_safety.schemas import (
    COCO_SKELETON_EDGES,
    LEFT_HIP_IDX,
    RIGHT_HIP_IDX,
    FallClassifierConfig,
)

logger = logging.getLogger("redline.fall_stgcn")

NUM_COCO_JOINTS: int = 17
NUM_STGCN_CHANNELS: int = 5  # (x_iso, y_iso, dx, dy, conf)


def preprocess_skeleton_window(
    window: np.ndarray,
    target_len: int = 30,
    min_joint_conf: float = 0.15,
    savgol_window: int = 7,
    savgol_polyorder: int = 2,
) -> np.ndarray:
    """Convert a (L, 17, 3) skeleton sequence into (5, T, 17) aspect-preserving ST-GCN features.

    Channels: [x_iso, y_iso, dx, dy, conf].
    - Uses a single uniform isotropic scale S = max(person_h, person_w) across the window so
      body aspect-ratio collapse and vertical fall velocity (dy) are preserved.
    - Centers at the early-window hip midpoint (or bbox center) to retain downward drop.
    - Applies Savitzky-Golay smoothing along time and zeros (dx, dy) for low-confidence joints.
    """
    arr = np.asarray(window, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] != NUM_COCO_JOINTS or arr.shape[2] != 3:
        raise ValueError(f"Expected window shape (L, 17, 3), got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("Cannot preprocess an empty skeleton window.")

    if arr.shape[0] < target_len:
        pad_n = target_len - arr.shape[0]
        pad = np.repeat(arr[-1:, :, :], pad_n, axis=0)
        arr = np.concatenate([arr, pad], axis=0)
    elif arr.shape[0] > target_len:
        arr = arr[-target_len:].copy()
    else:
        arr = arr.copy()

    T = target_len
    orig_conf = np.clip(arr[:, :, 2], 0.0, 1.0)
    x = arr[:, :, 0].copy()
    y = arr[:, :, 1].copy()

    # Interpolate occluded joint coordinates across valid frames so SavGol stays smooth.
    t_grid = np.arange(T, dtype=np.float32)
    always_invalid_joints: list[int] = []
    for v in range(NUM_COCO_JOINTS):
        valid_idx = np.where(orig_conf[:, v] >= min_joint_conf)[0]
        if len(valid_idx) == 0:
            always_invalid_joints.append(v)
        elif len(valid_idx) < T:
            x[:, v] = np.interp(t_grid, valid_idx, x[valid_idx, v])
            y[:, v] = np.interp(t_grid, valid_idx, y[valid_idx, v])

    # Compute window-level uniform scale S and early-window anchor center (cx, cy).
    widths: list[float] = []
    heights: list[float] = []
    early_centers_x: list[float] = []
    early_centers_y: list[float] = []
    all_centers_x: list[float] = []
    all_centers_y: list[float] = []
    early_end = max(1, T // 3)

    for t in range(T):
        valid = orig_conf[t] >= min_joint_conf
        if int(np.count_nonzero(valid)) >= 2:
            xs_t = x[t, valid]
            ys_t = y[t, valid]
            w_t = float(np.max(xs_t) - np.min(xs_t))
            h_t = float(np.max(ys_t) - np.min(ys_t))
            widths.append(w_t)
            heights.append(h_t)
            bcx = float(0.5 * (np.min(xs_t) + np.max(xs_t)))
            bcy = float(0.5 * (np.min(ys_t) + np.max(ys_t)))
            all_centers_x.append(bcx)
            all_centers_y.append(bcy)

            if t < early_end:
                if orig_conf[t, LEFT_HIP_IDX] >= min_joint_conf and orig_conf[t, RIGHT_HIP_IDX] >= min_joint_conf:
                    early_centers_x.append(float(0.5 * (x[t, LEFT_HIP_IDX] + x[t, RIGHT_HIP_IDX])))
                    early_centers_y.append(float(0.5 * (y[t, LEFT_HIP_IDX] + y[t, RIGHT_HIP_IDX])))
                else:
                    early_centers_x.append(bcx)
                    early_centers_y.append(bcy)

    if heights and widths:
        scale = max(float(np.percentile(heights, 90)), float(np.percentile(widths, 90)), 1.0)
    else:
        scale = max(float(np.max(x) - np.min(x)), float(np.max(y) - np.min(y)), 1.0)

    if early_centers_x:
        cx = float(np.median(early_centers_x))
        cy = float(np.median(early_centers_y))
    elif all_centers_x:
        cx = float(np.median(all_centers_x))
        cy = float(np.median(all_centers_y))
    else:
        cx = float(np.median(x))
        cy = float(np.median(y))

    for v in always_invalid_joints:
        x[:, v] = cx
        y[:, v] = cy

    x_iso = np.clip((x - cx) / scale, -4.0, 4.0)
    y_iso = np.clip((y - cy) / scale, -4.0, 4.0)

    # Temporal Savitzky-Golay smoothing along time axis.
    sg_win = min(savgol_window, T if T % 2 == 1 else T - 1)
    if sg_win % 2 == 0:
        sg_win -= 1
    if sg_win >= 3 and sg_win > savgol_polyorder:
        x_iso = savgol_filter(x_iso, window_length=sg_win, polyorder=savgol_polyorder, axis=0, mode="interp")
        y_iso = savgol_filter(y_iso, window_length=sg_win, polyorder=savgol_polyorder, axis=0, mode="interp")

    dx = np.zeros_like(x_iso)
    dy = np.zeros_like(y_iso)
    dx[1:] = x_iso[1:] - x_iso[:-1]
    dy[1:] = y_iso[1:] - y_iso[:-1]

    # Zero out velocities where either endpoint joint is below min_joint_conf.
    low_conf = orig_conf < min_joint_conf
    pair_low = low_conf.copy()
    pair_low[1:] |= low_conf[:-1]
    dx[pair_low] = 0.0
    dy[pair_low] = 0.0

    stacked = np.stack([x_iso, y_iso, dx, dy, orig_conf], axis=0)
    return np.nan_to_num(stacked, nan=0.0, posinf=4.0, neginf=-4.0).astype(np.float32)


def build_coco_adjacency() -> torch.Tensor:
    """Build 3-partition normalized adjacency tensor (3, 17, 17) for COCO 17-point skeleton."""
    adj: dict[int, list[int]] = {i: [] for i in range(NUM_COCO_JOINTS)}
    for u, v in COCO_SKELETON_EDGES:
        adj[u].append(v)
        adj[v].append(u)

    # Hop distance from torso core (shoulders & hips).
    torso_roots = (5, 6, 11, 12)
    dist = [999] * NUM_COCO_JOINTS
    q: deque[int] = deque()
    for r in torso_roots:
        dist[r] = 0
        q.append(r)
    while q:
        cur = q.popleft()
        for nb in adj[cur]:
            if dist[nb] > dist[cur] + 1:
                dist[nb] = dist[cur] + 1
                q.append(nb)

    A = np.zeros((3, NUM_COCO_JOINTS, NUM_COCO_JOINTS), dtype=np.float32)
    A[0] = np.eye(NUM_COCO_JOINTS, dtype=np.float32)  # self-loops

    for u in range(NUM_COCO_JOINTS):
        for v in adj[u]:
            if dist[v] < dist[u]:
                A[1, u, v] = 1.0  # centripetal (inward toward torso)
            else:
                A[2, u, v] = 1.0  # centrifugal / equal

    for k in range(3):
        deg = A[k].sum(axis=1, keepdims=True)
        deg[deg == 0.0] = 1.0
        A[k] = A[k] / deg

    return torch.from_numpy(A)


class _SpatialGraphConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_subsets: int = 3) -> None:
        super().__init__()
        self.num_subsets = num_subsets
        self.conv = nn.Conv2d(in_channels, out_channels * num_subsets, kernel_size=1)
        self.edge_importance = nn.Parameter(torch.ones(num_subsets, NUM_COCO_JOINTS, NUM_COCO_JOINTS))

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V), A: (K, V, V)
        n, _, t, v = x.shape
        z = self.conv(x).view(n, self.num_subsets, -1, t, v)
        weighted_A = A * self.edge_importance
        return torch.einsum("nkctv,kvw->nctw", z, weighted_A)


class _STGCNBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.gcn = _SpatialGraphConv(in_channels, out_channels)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=(5, 1), padding=(2, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),
        )
        if in_channels == out_channels:
            self.residual: nn.Module = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
            )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        out = self.tcn(self.gcn(x, A))
        return self.act(out + res)


class FallSTGCN(nn.Module):
    """Lightweight 3-block Spatio-Temporal Graph Convolutional Network for fall classification."""

    def __init__(
        self,
        in_channels: int = NUM_STGCN_CHANNELS,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.register_buffer("A", build_coco_adjacency())
        self.data_bn = nn.BatchNorm1d(in_channels * NUM_COCO_JOINTS)
        self.blocks = nn.ModuleList(
            [
                _STGCNBlock(in_channels, 32, dropout=dropout),
                _STGCNBlock(32, 64, dropout=dropout),
                _STGCNBlock(64, 64, dropout=dropout),
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(128, 32),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on (N, C=5, T, V=17) returning binary fall logits (N, 1)."""
        n, c, t, v = x.shape
        x_bn = self.data_bn(x.permute(0, 1, 3, 2).contiguous().view(n, c * v, t))
        h = x_bn.view(n, c, v, t).permute(0, 1, 3, 2).contiguous()

        for block in self.blocks:
            h = block(h, self.A)

        avg_pool = h.mean(dim=(2, 3))
        max_pool = h.amax(dim=(2, 3))
        feat = torch.cat([avg_pool, max_pool], dim=1)
        return self.head(feat)


class FallSTGCNPredictor:
    """Inference wrapper for batched Path A ST-GCN fall probability scoring."""

    def __init__(
        self,
        config: FallClassifierConfig,
        allow_uninitialized: bool = False,
    ) -> None:
        self.config = config
        cuda_ok = torch.cuda.is_available() and str(config.device).lower() != "cpu"
        self.device = torch.device(f"cuda:{config.device}" if cuda_ok else "cpu")

        self.model = FallSTGCN(in_channels=NUM_STGCN_CHANNELS, dropout=0.0).to(self.device)
        weights_file = Path(config.weights_path)
        if weights_file.exists():
            ckpt = torch.load(weights_file, map_location=self.device, weights_only=True)
            state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            self.model.load_state_dict(state_dict)
            meta_file = weights_file.with_name(f"{weights_file.stem}_meta.json")
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if meta.get("in_channels") not in (None, NUM_STGCN_CHANNELS):
                        logger.warning(
                            "ST-GCN meta in_channels=%s != expected %s (%s)",
                            meta.get("in_channels"),
                            NUM_STGCN_CHANNELS,
                            meta_file,
                        )
                    if meta.get("window_size") not in (None, config.window_size):
                        logger.warning(
                            "ST-GCN meta window_size=%s != config window_size=%s (%s)",
                            meta.get("window_size"),
                            config.window_size,
                            meta_file,
                        )
                    if meta.get("normalization") not in (None, "window_isotropic_early_hip_center"):
                        logger.warning(
                            "ST-GCN meta normalization='%s' differs from live preprocessor.",
                            meta.get("normalization"),
                        )
                except Exception as exc:
                    logger.warning("Failed to parse ST-GCN meta file %s: %s", meta_file, exc)
        elif not allow_uninitialized:
            raise FileNotFoundError(
                f"ST-GCN weights not found at {weights_file}. Run scripts/train_stgcn_fall.py first."
            )
        self.model.eval()

    @torch.inference_mode()
    def predict_batch(self, raw_windows: list[np.ndarray]) -> tuple[list[float], float]:
        """Preprocess and run batched ST-GCN inference, returning (probabilities, latency_ms)."""
        if not raw_windows:
            return [], 0.0

        t0 = time.perf_counter()
        feat_list: list[np.ndarray] = []
        for idx, w in enumerate(raw_windows):
            feat = preprocess_skeleton_window(
                w,
                target_len=self.config.window_size,
                min_joint_conf=self.config.min_joint_conf,
                savgol_window=self.config.savgol_window,
                savgol_polyorder=self.config.savgol_polyorder,
            )
            if feat.shape != (NUM_STGCN_CHANNELS, self.config.window_size, NUM_COCO_JOINTS):
                logger.warning(
                    "Unexpected ST-GCN feature shape at batch index %d: %s",
                    idx,
                    feat.shape,
                )
            elif not np.isfinite(feat).all():
                logger.warning("Non-finite values detected in ST-GCN window %d; sanitizing.", idx)
                feat = np.nan_to_num(feat, nan=0.0, posinf=4.0, neginf=-4.0)
            feat_list.append(feat)

        feats = np.stack(feat_list, axis=0)
        tensor = torch.from_numpy(feats).to(self.device, non_blocking=True)
        logits = self.model(tensor).squeeze(-1)
        probs = torch.sigmoid(logits).detach().cpu().tolist()
        if isinstance(probs, float):
            probs = [probs]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return [float(p) for p in probs], latency_ms
