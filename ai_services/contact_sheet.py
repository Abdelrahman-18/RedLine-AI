"""Horizontal 1-to-3 frame JPEG contact sheet builder for Gemini alert triage."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

_DEFAULT_LABELS_BY_COUNT: dict[int, list[str]] = {
    1: ["T=0 ALERT"],
    2: ["T-2s BEFORE", "T=0 ALERT"],
    3: ["T-2s BEFORE", "T=0 ALERT", "T+2s AFTER"],
}
_HEADER_HEIGHT_PX = 28
_DIVIDER_WIDTH_PX = 2


def _load_frame_bgr(item: np.ndarray | str | Path) -> np.ndarray:
    """Load a BGR uint8 numpy image from an array or filesystem path."""
    if isinstance(item, (str, Path)):
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(f"Frame image not found: {path}")
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise ValueError(f"Failed to decode image file: {path}")
        return img

    if not isinstance(item, np.ndarray):
        raise TypeError(f"Expected np.ndarray, str, or Path; got {type(item).__name__}")
    if item.size == 0:
        raise ValueError("Input frame array is empty.")

    arr = item if item.dtype == np.uint8 else np.clip(item, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    raise ValueError(f"Unsupported frame array shape: {arr.shape}")


def _annotate_header(tile: np.ndarray, label: str) -> np.ndarray:
    """Prepend a crisp dark label strip above a single contact-sheet tile."""
    _, w = tile.shape[:2]
    header = np.full((_HEADER_HEIGHT_PX, w, 3), (20, 24, 30), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    thickness = 1
    (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
    if tw > max(10, w - 12):
        font_scale = max(0.32, font_scale * (max(10, w - 12) / float(tw)))
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
    text_x = max(6, (w - tw) // 2)
    text_y = (_HEADER_HEIGHT_PX + th) // 2
    accent = (0, 0, 235) if "ALERT" in label.upper() else (0, 195, 255)
    cv2.line(header, (0, _HEADER_HEIGHT_PX - 1), (w - 1, _HEADER_HEIGHT_PX - 1), accent, 1)
    cv2.putText(
        header,
        label,
        (text_x, text_y),
        font,
        font_scale,
        (245, 248, 252),
        thickness,
        cv2.LINE_AA,
    )
    return np.vstack([header, tile])


def build_contact_sheet_jpeg(
    frames: Sequence[np.ndarray | str | Path],
    labels: Optional[Sequence[str]] = None,
    max_width: int = 1280,
    quality: int = 85,
) -> bytes:
    """Stitch 1 to 3 frames horizontally with top label strips into a single JPEG byte string."""
    if not frames:
        raise ValueError("build_contact_sheet_jpeg requires at least 1 frame.")
    if max_width < 64:
        raise ValueError(f"max_width must be >= 64, got {max_width}")

    selected = list(frames[:3])
    loaded = [_load_frame_bgr(f) for f in selected]
    count = len(loaded)

    if labels is not None:
        resolved_labels = [str(lbl) for lbl in labels[:count]]
        while len(resolved_labels) < count:
            resolved_labels.append(f"FRAME {len(resolved_labels) + 1}")
    else:
        resolved_labels = list(_DEFAULT_LABELS_BY_COUNT[count])

    # Normalize all tiles to a shared height while preserving each frame's aspect ratio.
    target_h = min(max(img.shape[0] for img in loaded), 720)
    resized_tiles: list[np.ndarray] = []
    for img in loaded:
        ih, iw = img.shape[:2]
        scale = float(target_h) / float(ih)
        new_w = max(1, int(round(iw * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized_tiles.append(cv2.resize(img, (new_w, target_h), interpolation=interp))

    total_dividers = _DIVIDER_WIDTH_PX * (count - 1)
    total_w = sum(t.shape[1] for t in resized_tiles) + total_dividers
    if total_w > max_width:
        avail_w = max(count, max_width - total_dividers)
        w_scale = float(avail_w) / float(sum(t.shape[1] for t in resized_tiles))
        scaled_tiles: list[np.ndarray] = []
        for tile in resized_tiles:
            th, tw = tile.shape[:2]
            nw = max(1, int(round(tw * w_scale)))
            nh = max(1, int(round(th * w_scale)))
            scaled_tiles.append(cv2.resize(tile, (nw, nh), interpolation=cv2.INTER_AREA))
        # Ensure all heights match exactly after rounding for np.hstack.
        min_h = min(t.shape[0] for t in scaled_tiles)
        resized_tiles = [t[:min_h, :] for t in scaled_tiles]

    labeled_tiles = [
        _annotate_header(tile, lbl) for tile, lbl in zip(resized_tiles, resolved_labels)
    ]

    if count == 1:
        stitched = labeled_tiles[0]
    else:
        strip_h = labeled_tiles[0].shape[0]
        divider = np.full((strip_h, _DIVIDER_WIDTH_PX, 3), (45, 52, 64), dtype=np.uint8)
        parts: list[np.ndarray] = []
        for idx, tile in enumerate(labeled_tiles):
            if idx > 0:
                parts.append(divider)
            parts.append(tile)
        stitched = np.hstack(parts)

    if stitched.shape[1] > max_width:
        sh, sw = stitched.shape[:2]
        scale = float(max_width) / float(sw)
        stitched = cv2.resize(
            stitched,
            (max_width, max(1, int(round(sh * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    ok, buf = cv2.imencode(
        ".jpg",
        stitched,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(quality, 1, 100))],
    )
    if not ok:
        raise RuntimeError("cv2.imencode failed while building contact sheet JPEG.")
    return buf.tobytes()


def build_contact_sheet_base64(
    frames: Sequence[np.ndarray | str | Path],
    labels: Optional[Sequence[str]] = None,
    max_width: int = 1280,
    quality: int = 85,
) -> str:
    """Build a contact sheet JPEG and return it encoded as an ASCII base64 string."""
    jpeg_bytes = build_contact_sheet_jpeg(
        frames=frames,
        labels=labels,
        max_width=max_width,
        quality=quality,
    )
    return base64.b64encode(jpeg_bytes).decode("ascii")
