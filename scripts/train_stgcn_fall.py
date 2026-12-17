"""Train and evaluate the lightweight FallSTGCN on FallVision (strict stem-grouped split)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = REPO_ROOT / ".tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TEMP", str(TMP_DIR))

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vision_engine.track_safety.fall_stgcn import (
    NUM_COCO_JOINTS,
    NUM_STGCN_CHANNELS,
    FallSTGCN,
    preprocess_skeleton_window,
)
from vision_engine.track_safety.schemas import COCO_FLIP_PAIRS

WINDOW_SIZE = 30
STRIDE_EVAL = 5
MIN_JOINT_CONF = 0.15


@dataclass
class FallSequence:
    seq_id: str
    stem: str
    subset: str
    label: int  # 1 = Fall, 0 = No Fall
    poses: np.ndarray  # (L, 17, 3) float32


def _extract_subset(stem: str) -> str:
    upper = stem.upper()
    for prefix in ("S_D", "S_M", "S_N"):
        if upper.startswith(prefix):
            return prefix
    return "OTHER"


def _skeleton_stats(sk: np.ndarray) -> tuple[float, float, float, float]:
    """Return (cx, cy, bbox_area, mean_conf) for a single (17, 3) skeleton."""
    confs = sk[:, 2]
    valid = confs >= MIN_JOINT_CONF
    pts = sk[valid, :2] if int(np.count_nonzero(valid)) >= 2 else sk[:, :2]
    xmin, ymin = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    xmax, ymax = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    area = max(1.0, (xmax - xmin) * (ymax - ymin))
    return cx, cy, area, float(np.mean(confs))


def _parse_fallvision_csv(csv_path: Path) -> np.ndarray:
    """Parse a single FallVision CSV into a continuous single-subject (L, 17, 3) array."""
    frames_raw: dict[int, list[np.ndarray]] = {}
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        buf: list[list[float]] = []
        cur_frame: int | None = None
        for row in reader:
            if len(row) < 5:
                continue
            fr = int(float(row[0]))
            x, y, c = float(row[2]), float(row[3]), float(row[4])
            if cur_frame is None:
                cur_frame = fr
            elif fr != cur_frame:
                arr = np.asarray(buf, dtype=np.float32)
                n_sk = len(arr) // NUM_COCO_JOINTS
                if n_sk > 0:
                    frames_raw[cur_frame] = [
                        arr[k * NUM_COCO_JOINTS : (k + 1) * NUM_COCO_JOINTS]
                        for k in range(n_sk)
                    ]
                buf = []
                cur_frame = fr
            buf.append([x, y, c])
        if cur_frame is not None and buf:
            arr = np.asarray(buf, dtype=np.float32)
            n_sk = len(arr) // NUM_COCO_JOINTS
            if n_sk > 0:
                frames_raw[cur_frame] = [
                    arr[k * NUM_COCO_JOINTS : (k + 1) * NUM_COCO_JOINTS]
                    for k in range(n_sk)
                ]

    frame_ids = sorted(frames_raw.keys())
    if not frame_ids:
        raise ValueError(f"No valid skeleton frames in {csv_path}")

    selected: list[tuple[int, np.ndarray]] = []
    prev_center: tuple[float, float] | None = None

    for fr in frame_ids:
        cands = frames_raw[fr]
        if len(cands) == 1:
            chosen = cands[0]
            cx, cy, _, _ = _skeleton_stats(chosen)
        elif prev_center is None:
            scored = []
            for sk in cands:
                cx, cy, area, mconf = _skeleton_stats(sk)
                scored.append((area * max(mconf, 0.05), cx, cy, sk))
            scored.sort(key=lambda t: t[0], reverse=True)
            _, cx, cy, chosen = scored[0]
        else:
            px, py = prev_center
            best = None
            for sk in cands:
                scx, scy, area, mconf = _skeleton_stats(sk)
                dist = math.hypot(scx - px, scy - py)
                score = dist - (5.0 * mconf if dist > 150.0 else 0.0)
                if best is None or score < best[0]:
                    best = (score, scx, scy, sk)
            assert best is not None
            _, cx, cy, chosen = best
        prev_center = (cx, cy)
        selected.append((fr, chosen))

    # Linearly interpolate short frame gaps (1 < gap <= 5) so SavGol sees uniform cadence.
    out_poses: list[np.ndarray] = [selected[0][1]]
    for idx in range(1, len(selected)):
        prev_fr, prev_sk = selected[idx - 1]
        cur_fr, cur_sk = selected[idx]
        gap = cur_fr - prev_fr
        if 1 < gap <= 5:
            for step in range(1, gap):
                alpha = step / float(gap)
                interp_sk = (1.0 - alpha) * prev_sk + alpha * cur_sk
                out_poses.append(interp_sk.astype(np.float32))
        out_poses.append(cur_sk)

    return np.stack(out_poses, axis=0).astype(np.float32)


def load_or_parse_fallvision(dataset_dir: Path, cache_path: Path) -> list[FallSequence]:
    """Load parsed Stand-subset FallVision sequences (excluding B_D_* bed clips)."""
    if cache_path.exists():
        print(f"[Data] Loading cached FallVision sequences from {cache_path}...")
        npz = np.load(cache_path, allow_pickle=False)
        seq_ids = npz["seq_ids"]
        stems = npz["stems"]
        subsets = npz["subsets"]
        labels = npz["labels"]
        lengths = npz["lengths"]
        flat = npz["poses_flat"]
        seqs: list[FallSequence] = []
        offset = 0
        for sid, stem, sub, lbl, L in zip(seq_ids, stems, subsets, labels, lengths):
            L_int = int(L)
            seqs.append(
                FallSequence(
                    seq_id=str(sid),
                    stem=str(stem),
                    subset=str(sub),
                    label=int(lbl),
                    poses=flat[offset : offset + L_int],
                )
            )
            offset += L_int
        print(f"[Data] Loaded {len(seqs)} sequences from cache.")
        return seqs

    print(f"[Data] Parsing FallVision CSVs under {dataset_dir} (excluding B_D_* bed clips)...")
    csv_files = sorted(dataset_dir.rglob("*.csv"))
    seqs = []
    skipped_bed = 0
    for p in csv_files:
        if p.stem.upper().startswith("B_D"):
            skipped_bed += 1
            continue
        parent = p.parent.name.lower()
        if parent.startswith("f_"):
            label = 1
        elif parent.startswith("nf_"):
            label = 0
        else:
            continue
        poses = _parse_fallvision_csv(p)
        seqs.append(
            FallSequence(
                seq_id=f"{p.parent.name}/{p.name}",
                stem=p.stem,
                subset=_extract_subset(p.stem),
                label=label,
                poses=poses,
            )
        )

    print(f"[Data] Parsed {len(seqs)} Stand sequences (skipped {skipped_bed} B_D_* bed clips).")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        seq_ids=np.array([s.seq_id for s in seqs]),
        stems=np.array([s.stem for s in seqs]),
        subsets=np.array([s.subset for s in seqs]),
        labels=np.array([s.label for s in seqs], dtype=np.int64),
        lengths=np.array([len(s.poses) for s in seqs], dtype=np.int64),
        poses_flat=np.concatenate([s.poses for s in seqs], axis=0),
    )
    print(f"[Data] Saved parsed cache to {cache_path}")
    return seqs


def stem_grouped_split(
    seqs: list[FallSequence],
    seed: int = 42,
) -> tuple[list[FallSequence], list[FallSequence], list[FallSequence]]:
    """Stratified 75% train / 15% val / 10% test split grouped strictly by filename stem."""
    stem_to_subset: dict[str, str] = {}
    for s in seqs:
        stem_to_subset.setdefault(s.stem, s.subset)

    unique_stems = sorted(stem_to_subset.keys())
    strata = [stem_to_subset[st] for st in unique_stems]

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_idx, temp_idx = next(sss1.split(unique_stems, strata))
    train_stems = {unique_stems[i] for i in train_idx}

    temp_stems = [unique_stems[i] for i in temp_idx]
    temp_strata = [strata[i] for i in temp_idx]
    # Split remaining 25% into 15% val (0.6 of 25%) and 10% test (0.4 of 25%).
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=seed)
    val_rel, test_rel = next(sss2.split(temp_stems, temp_strata))
    val_stems = {temp_stems[i] for i in val_rel}
    test_stems = {temp_stems[i] for i in test_rel}

    assert not (train_stems & val_stems)
    assert not (train_stems & test_stems)
    assert not (val_stems & test_stems)

    train_seqs = [s for s in seqs if s.stem in train_stems]
    val_seqs = [s for s in seqs if s.stem in val_stems]
    test_seqs = [s for s in seqs if s.stem in test_stems]
    return train_seqs, val_seqs, test_seqs


def _motion_activity_scores(poses: np.ndarray) -> np.ndarray:
    """Compute per-frame downward torso drop + torso aspect-ratio jump score."""
    L = len(poses)
    y_torso = np.zeros(L, dtype=np.float32)
    aspect = np.ones(L, dtype=np.float32)

    for t in range(L):
        sk = poses[t]
        valid = sk[:, 2] >= MIN_JOINT_CONF
        pts = sk[valid, :2] if int(np.count_nonzero(valid)) >= 2 else sk[:, :2]
        w = max(float(np.max(pts[:, 0]) - np.min(pts[:, 0])), 1.0)
        h = max(float(np.max(pts[:, 1]) - np.min(pts[:, 1])), 1.0)
        aspect[t] = w / h

        torso_idx = [5, 6, 11, 12]
        t_valid = [i for i in torso_idx if sk[i, 2] >= MIN_JOINT_CONF]
        if t_valid:
            y_torso[t] = float(np.mean(sk[t_valid, 1]))
        else:
            y_torso[t] = float(0.5 * (np.min(pts[:, 1]) + np.max(pts[:, 1])))

    y_smooth = uniform_filter1d(y_torso, size=min(5, L), mode="nearest")
    a_smooth = uniform_filter1d(aspect, size=min(5, L), mode="nearest")

    step = min(6, max(1, L - 1))
    dy_drop = np.zeros(L, dtype=np.float32)
    da_jump = np.zeros(L, dtype=np.float32)
    if L > step:
        dy_drop[step:] = np.maximum(0.0, y_smooth[step:] - y_smooth[:-step])
        da_jump[step:] = np.maximum(0.0, a_smooth[step:] - a_smooth[:-step])

    dy_z = dy_drop / (float(np.std(dy_drop)) + 1e-6)
    da_z = da_jump / (float(np.std(da_jump)) + 1e-6)
    return dy_z + da_z


def extract_representative_windows(
    seq: FallSequence,
    for_training: bool = True,
) -> list[np.ndarray]:
    """Extract clean active-fall windows for Fall clips and diverse normal windows for No-Fall."""
    L = len(seq.poses)
    if L <= WINDOW_SIZE:
        return [seq.poses.copy()]

    max_start = L - WINDOW_SIZE
    if seq.label == 1:
        scores = _motion_activity_scores(seq.poses)
        t_peak = int(np.argmax(scores))
        center_start = int(np.clip(t_peak - WINDOW_SIZE // 2, 0, max_start))
        offsets = (-8, 0, 8) if for_training else (0,)
        starts = sorted({int(np.clip(center_start + off, 0, max_start)) for off in offsets})
        return [seq.poses[s : s + WINDOW_SIZE].copy() for s in starts]

    # No-Fall: evenly spaced windows + peak motion window (hard negative normal posture).
    n_even = 3 if for_training else 2
    starts = {int(round(v)) for v in np.linspace(0, max_start, num=n_even)}
    if for_training:
        scores = _motion_activity_scores(seq.poses)
        t_peak = int(np.argmax(scores))
        starts.add(int(np.clip(t_peak - WINDOW_SIZE // 2, 0, max_start)))
    return [seq.poses[s : s + WINDOW_SIZE].copy() for s in sorted(starts)]


def extract_dense_sliding_windows(poses: np.ndarray, stride: int = STRIDE_EVAL) -> list[np.ndarray]:
    """Extract dense sliding windows across a full clip mirroring live Path A buffering."""
    L = len(poses)
    if L <= WINDOW_SIZE:
        return [poses.copy()]
    starts = list(range(0, L - WINDOW_SIZE + 1, stride))
    if starts[-1] != L - WINDOW_SIZE:
        starts.append(L - WINDOW_SIZE)
    return [poses[s : s + WINDOW_SIZE].copy() for s in starts]


def _augment_raw_window(window: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply train-only horizontal flip (with COCO joint swap) and temporal speed scaling."""
    arr = window.copy()

    # 1. Temporal speed scaling (0.85x to 1.15x)
    if rng.random() < 0.5 and len(arr) >= 12:
        rate = rng.uniform(0.85, 1.15)
        orig_len = len(arr)
        new_len = max(10, int(round(orig_len / rate)))
        src_t = np.arange(orig_len, dtype=np.float32)
        dst_t = np.linspace(0, orig_len - 1, new_len, dtype=np.float32)
        resampled = np.zeros((new_len, NUM_COCO_JOINTS, 3), dtype=np.float32)
        for v in range(NUM_COCO_JOINTS):
            for c in range(3):
                resampled[:, v, c] = np.interp(dst_t, src_t, arr[:, v, c])
        if new_len >= WINDOW_SIZE:
            start = (new_len - WINDOW_SIZE) // 2
            arr = resampled[start : start + WINDOW_SIZE]
        else:
            pad = np.repeat(resampled[-1:, :, :], WINDOW_SIZE - new_len, axis=0)
            arr = np.concatenate([resampled, pad], axis=0)

    # 2. Horizontal mirror + COCO left/right joint index swap
    if rng.random() < 0.5:
        valid = arr[:, :, 2] >= MIN_JOINT_CONF
        x_center = float(np.median(arr[valid, 0])) if np.any(valid) else float(np.median(arr[:, :, 0]))
        arr[:, :, 0] = 2.0 * x_center - arr[:, :, 0]
        for l_idx, r_idx in COCO_FLIP_PAIRS:
            tmp = arr[:, l_idx, :].copy()
            arr[:, l_idx, :] = arr[:, r_idx, :]
            arr[:, r_idx, :] = tmp

    return arr


class FallWindowDataset(Dataset):
    """Dataset yielding preprocessed (5, T, 17) tensors with optional train augmentations."""

    def __init__(
        self,
        samples: list[tuple[np.ndarray, int]],
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.augment = augment
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw_win, label = self.samples[idx]
        if self.augment:
            raw_win = _augment_raw_window(raw_win, self.rng)

        feat = preprocess_skeleton_window(raw_win, target_len=WINDOW_SIZE, min_joint_conf=MIN_JOINT_CONF)
        if self.augment:
            # Mild Gaussian coordinate jitter on normalized coords (zeroed on low-conf joints).
            conf_mask = feat[4] >= MIN_JOINT_CONF
            noise = self.np_rng.normal(0.0, 0.015, size=(2, WINDOW_SIZE, NUM_COCO_JOINTS)).astype(np.float32)
            noise[:, ~conf_mask] = 0.0
            feat[:2] += noise

        return torch.from_numpy(feat), torch.tensor(float(label), dtype=torch.float32)


@torch.inference_mode()
def evaluate_windows(
    model: FallSTGCN,
    samples: list[tuple[np.ndarray, int]],
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, object]:
    model.eval()
    feats = np.stack(
        [preprocess_skeleton_window(w, target_len=WINDOW_SIZE, min_joint_conf=MIN_JOINT_CONF) for w, _ in samples],
        axis=0,
    )
    labels = np.array([lbl for _, lbl in samples], dtype=np.int64)

    probs_list: list[float] = []
    for i in range(0, len(feats), batch_size):
        batch = torch.from_numpy(feats[i : i + batch_size]).to(device)
        logits = model(batch).squeeze(-1)
        probs_list.extend(torch.sigmoid(logits).cpu().tolist())

    probs = np.asarray(probs_list, dtype=np.float32)
    preds = (probs >= 0.5).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.0,
        "cm": confusion_matrix(labels, preds).tolist(),
        "probs": probs,
        "labels": labels,
    }


@torch.inference_mode()
def evaluate_sequences(
    model: FallSTGCN,
    seqs: list[FallSequence],
    device: torch.device,
    stride: int = STRIDE_EVAL,
    batch_size: int = 256,
) -> dict[str, object]:
    """Sequence-level evaluation: seq_prob = max(window_probs) over dense sliding windows."""
    model.eval()
    all_feats: list[np.ndarray] = []
    seq_slices: list[tuple[int, int, int]] = []  # (start_idx, end_idx, label)

    for s in seqs:
        wins = extract_dense_sliding_windows(s.poses, stride=stride)
        start_i = len(all_feats)
        for w in wins:
            all_feats.append(
                preprocess_skeleton_window(w, target_len=WINDOW_SIZE, min_joint_conf=MIN_JOINT_CONF)
            )
        seq_slices.append((start_i, len(all_feats), s.label))

    feats_np = np.stack(all_feats, axis=0)
    win_probs: list[float] = []
    for i in range(0, len(feats_np), batch_size):
        batch = torch.from_numpy(feats_np[i : i + batch_size]).to(device)
        logits = model(batch).squeeze(-1)
        win_probs.extend(torch.sigmoid(logits).cpu().tolist())

    seq_probs = np.array([max(win_probs[a:b]) for a, b, _ in seq_slices], dtype=np.float32)
    seq_labels = np.array([lbl for _, _, lbl in seq_slices], dtype=np.int64)
    seq_preds = (seq_probs >= 0.5).astype(np.int64)

    return {
        "accuracy": float(accuracy_score(seq_labels, seq_preds)),
        "precision": float(precision_score(seq_labels, seq_preds, zero_division=0)),
        "recall": float(recall_score(seq_labels, seq_preds, zero_division=0)),
        "f1": float(f1_score(seq_labels, seq_preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(seq_labels, seq_probs)) if len(np.unique(seq_labels)) > 1 else 0.0,
        "cm": confusion_matrix(seq_labels, seq_preds).tolist(),
        "probs": seq_probs,
        "labels": seq_labels,
    }


@torch.inference_mode()
def benchmark_latency(model: FallSTGCN, device: torch.device, batch_size: int) -> tuple[float, float]:
    model.eval()
    dummy = torch.randn(batch_size, NUM_STGCN_CHANNELS, WINDOW_SIZE, NUM_COCO_JOINTS, device=device)
    for _ in range(25):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    times_ms: list[float] = []
    for _ in range(200):
        t0 = time.perf_counter()
        _ = torch.sigmoid(model(dummy))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times_ms)), float(np.percentile(times_ms, 95))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FallSTGCN on FallVision Stand CSVs.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "FallVision")
    parser.add_argument("--weights-out", type=Path, default=REPO_ROOT / "weights" / "stgcn_fallvision.pt")
    parser.add_argument("--metrics-out", type=Path, default=REPO_ROOT / "outputs" / "stgcn_fall_metrics.md")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Train ST-GCN] Device={device}")

    cache_path = REPO_ROOT / ".cache" / "fallvision_stand_parsed.npz"
    seqs = load_or_parse_fallvision(args.data_dir, cache_path)
    train_seqs, val_seqs, test_seqs = stem_grouped_split(seqs, seed=args.seed)
    print(
        f"[Split] Sequences: train={len(train_seqs)} (fall={sum(s.label for s in train_seqs)}), "
        f"val={len(val_seqs)} (fall={sum(s.label for s in val_seqs)}), "
        f"test={len(test_seqs)} (fall={sum(s.label for s in test_seqs)})"
    )

    train_windows: list[tuple[np.ndarray, int]] = []
    for s in train_seqs:
        for w in extract_representative_windows(s, for_training=True):
            train_windows.append((w, s.label))

    test_windows: list[tuple[np.ndarray, int]] = []
    for s in test_seqs:
        for w in extract_representative_windows(s, for_training=False):
            test_windows.append((w, s.label))

    n_pos = sum(1 for _, lbl in train_windows if lbl == 1)
    n_neg = sum(1 for _, lbl in train_windows if lbl == 0)
    print(f"[Windows] train={len(train_windows)} (pos={n_pos}, neg={n_neg}) | test_rep={len(test_windows)}")

    train_ds = FallWindowDataset(train_windows, augment=True, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = FallSTGCN(in_channels=NUM_STGCN_CHANNELS, dropout=0.2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] FallSTGCN parameters: {n_params:,}")

    pos_weight = torch.tensor([n_neg / max(1, n_pos)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_score = (-1.0, -1.0)
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        scheduler.step()

        val_seq = evaluate_sequences(model, val_seqs, device=device, stride=STRIDE_EVAL)
        cur_score = (val_seq["f1"], val_seq["roc_auc"])
        if cur_score > best_score:
            best_score = cur_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"  Epoch {epoch:02d}/{args.epochs} | loss={total_loss/len(train_windows):.4f} | "
                f"val_seq F1={val_seq['f1']:.4f} Acc={val_seq['accuracy']:.4f} "
                f"AUC={val_seq['roc_auc']:.4f} (best={best_score[0]:.4f}@ep{best_epoch})"
            )

    assert best_state is not None
    args.weights_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state}, args.weights_out)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_seq_best = evaluate_sequences(model, val_seqs, device=device, stride=STRIDE_EVAL)
    test_seq = evaluate_sequences(model, test_seqs, device=device, stride=STRIDE_EVAL)
    test_win = evaluate_windows(model, test_windows, device=device)

    lat1_mean, lat1_p95 = benchmark_latency(model, device=device, batch_size=1)
    lat4_mean, lat4_p95 = benchmark_latency(model, device=device, batch_size=4)

    meta = {
        "architecture": "FallSTGCN",
        "in_channels": NUM_STGCN_CHANNELS,
        "channels": ["x_iso", "y_iso", "dx", "dy", "conf"],
        "window_size": WINDOW_SIZE,
        "min_joint_conf": MIN_JOINT_CONF,
        "savgol_window": 7,
        "savgol_polyorder": 2,
        "normalization": "window_isotropic_early_hip_center",
        "best_epoch": best_epoch,
        "num_parameters": n_params,
        "split_counts": {
            "train_sequences": len(train_seqs),
            "val_sequences": len(val_seqs),
            "test_sequences": len(test_seqs),
            "train_windows": len(train_windows),
        },
        "test_sequence_metrics": {k: v for k, v in test_seq.items() if k not in {"probs", "labels"}},
        "test_window_metrics": {k: v for k, v in test_win.items() if k not in {"probs", "labels"}},
    }
    meta_path = args.weights_out.with_name(f"{args.weights_out.stem}_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    cm_seq = test_seq["cm"]
    cm_win = test_win["cm"]
    md = "\n".join(
        [
            "# FallVision ST-GCN Evaluation Report",
            "",
            f"- **Weights:** `{args.weights_out}` (`{n_params:,}` params, best epoch `{best_epoch}/{args.epochs}`)",
            f"- **Preprocessing:** Window-level isotropic normalization (`5` channels: `x_iso, y_iso, dx, dy, conf`), SavGol (`win=7, poly=2`), low-conf `(dx, dy)` zeroing (`conf < {MIN_JOINT_CONF}`)",
            f"- **Split (Strict Stem-Grouped, `B_D_*` Excluded):** Train=`{len(train_seqs)}` seqs (`{len(train_windows)}` windows) | Val=`{len(val_seqs)}` seqs | Test=`{len(test_seqs)}` seqs (`{len(test_windows)}` rep windows)",
            "",
            "## Held-Out 10% Test Set — Sequence-Level (`max(window_prob)`, `stride=5`)",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| **Accuracy** | {test_seq['accuracy']:.4f} |",
            f"| **Precision** | {test_seq['precision']:.4f} |",
            f"| **Recall** | {test_seq['recall']:.4f} |",
            f"| **F1 Score** | **{test_seq['f1']:.4f}** |",
            f"| **ROC-AUC** | {test_seq['roc_auc']:.4f} |",
            f"| **Confusion Matrix (`[[TN, FP], [FN, TP]]`)** | `{cm_seq}` |",
            "",
            "## Held-Out 10% Test Set — Window-Level (Active Fall vs. Normal Windows)",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| **Accuracy** | {test_win['accuracy']:.4f} |",
            f"| **Precision** | {test_win['precision']:.4f} |",
            f"| **Recall** | {test_win['recall']:.4f} |",
            f"| **F1 Score** | **{test_win['f1']:.4f}** |",
            f"| **ROC-AUC** | {test_win['roc_auc']:.4f} |",
            f"| **Confusion Matrix (`[[TN, FP], [FN, TP]]`)** | `{cm_win}` |",
            "",
            "## Validation Sequence-Level Check (Best Epoch)",
            f"- Accuracy=`{val_seq_best['accuracy']:.4f}` | Precision=`{val_seq_best['precision']:.4f}` | Recall=`{val_seq_best['recall']:.4f}` | F1=`{val_seq_best['f1']:.4f}` | ROC-AUC=`{val_seq_best['roc_auc']:.4f}`",
            "",
            "## Inference Latency on RTX 3060",
            f"- **Batch=1:** mean **`{lat1_mean:.3f} ms`** | P95 `{lat1_p95:.3f} ms`",
            f"- **Batch=4:** mean **`{lat4_mean:.3f} ms`** | P95 `{lat4_p95:.3f} ms`",
            "",
        ]
    )
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(md, encoding="utf-8")

    print("\n=== HELD-OUT TEST RESULTS ===")
    print(f"Sequence-level: F1={test_seq['f1']:.4f} Acc={test_seq['accuracy']:.4f} Prec={test_seq['precision']:.4f} Rec={test_seq['recall']:.4f} AUC={test_seq['roc_auc']:.4f} CM={cm_seq}")
    print(f"Window-level:   F1={test_win['f1']:.4f} Acc={test_win['accuracy']:.4f} Prec={test_win['precision']:.4f} Rec={test_win['recall']:.4f} AUC={test_win['roc_auc']:.4f} CM={cm_win}")
    print(f"GPU Latency:    batch=1 {lat1_mean:.3f}ms (p95 {lat1_p95:.3f}ms) | batch=4 {lat4_mean:.3f}ms (p95 {lat4_p95:.3f}ms)")


if __name__ == "__main__":
    main()
