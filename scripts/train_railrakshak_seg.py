"""Fine-tune unmodified yolo26n-seg.pt on RailRakshak railway track masks."""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / ".cache" / "ultralytics"
TMP_DIR = REPO_ROOT / ".tmp"
for d in (CACHE_DIR, TMP_DIR, REPO_ROOT / "weights", REPO_ROOT / "outputs"):
    d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR))
os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TEMP", str(TMP_DIR))

from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def prepare_clean_railrakshak_yaml(seg_root: Path, val_ratio: float = 0.15) -> tuple[Path, dict[str, tuple[int, int]]]:
    """Create contiguous-block train/val manifests over ONLY verified labeled scenes."""
    img_base = seg_root / "train" / "images"
    lbl_base = seg_root / "train" / "labels"
    if not img_base.exists() or not lbl_base.exists():
        raise FileNotFoundError(f"Expected train/images and train/labels under {seg_root}")

    # Remove stale upstream Linux .cache files if present.
    for old_cache in lbl_base.rglob("*.cache"):
        old_cache.unlink()

    train_paths: list[str] = []
    val_paths: list[str] = []
    per_scene: dict[str, tuple[int, int]] = {}

    for scene_dir in sorted([p for p in img_base.iterdir() if p.is_dir()]):
        lbl_scene_dir = lbl_base / scene_dir.name
        if not lbl_scene_dir.exists():
            print(f"[Data] Skipping unlabeled scene: {scene_dir.name}")
            continue

        pairs = []
        for img_path in sorted(scene_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                lbl_path = lbl_scene_dir / f"{img_path.stem}.txt"
                if lbl_path.exists() and lbl_path.stat().st_size > 0:
                    pairs.append(img_path.resolve().as_posix())

        if not pairs:
            print(f"[Data] Skipping empty-label scene: {scene_dir.name}")
            continue

        n_val = max(1, int(round(len(pairs) * val_ratio)))
        n_train = len(pairs) - n_val
        train_paths.extend(pairs[:n_train])
        val_paths.extend(pairs[n_train:])
        per_scene[scene_dir.name] = (n_train, n_val)
        print(f"[Data] Scene {scene_dir.name:15s} -> train={n_train:4d}, val={n_val:3d}")

    if not train_paths or not val_paths:
        raise RuntimeError(f"Insufficient labeled pairs found under {seg_root}")

    train_txt = seg_root / "train_labeled.txt"
    val_txt = seg_root / "val_labeled.txt"
    train_txt.write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    val_txt.write_text("\n".join(val_paths) + "\n", encoding="utf-8")

    clean_yaml = seg_root / "data_clean.yaml"
    yaml_obj = {
        "path": seg_root.resolve().as_posix(),
        "train": "train_labeled.txt",
        "val": "val_labeled.txt",
        "nc": 1,
        "names": ["rail_track"],
    }
    with clean_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_obj, f, sort_keys=False)

    print(f"[Data] Wrote {clean_yaml} | total train={len(train_paths)}, val={len(val_paths)}")
    return clean_yaml, per_scene


def benchmark_seg_latency(model_path: Path, imgsz: int = 640) -> tuple[float, float]:
    model = YOLO(str(model_path))
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(5):
        model.predict(dummy, device=0, quantize=16, imgsz=imgsz, classes=[0], verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize(0)

    times: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        model.predict(dummy, device=0, quantize=16, imgsz=imgsz, classes=[0], verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize(0)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times)), float(np.percentile(times, 95))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune yolo26n-seg.pt on RailRakshak.")
    parser.add_argument(
        "--seg-root",
        type=Path,
        default=REPO_ROOT / "datasets" / "railrakshak" / "data" / "railway_seg",
    )
    parser.add_argument(
        "--base-weights",
        type=Path,
        default=REPO_ROOT / "weights" / "yolo26n-seg.pt",
    )
    parser.add_argument(
        "--weights-out",
        type=Path,
        default=REPO_ROOT / "weights" / "yolo26n_railrakshak_seg.pt",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=REPO_ROOT / "outputs" / "railrakshak_seg_metrics.md",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    clean_yaml, per_scene = prepare_clean_railrakshak_yaml(args.seg_root)
    project_dir = (REPO_ROOT / "runs" / "railrakshak").resolve().as_posix()
    run_name = "yolo26n_seg"

    batch_used = args.batch
    for attempt_batch in ([args.batch, 8] if args.batch > 8 else [args.batch]):
        try:
            batch_used = attempt_batch
            print(f"[Train YOLO-Seg] Starting {args.base_weights.name} | batch={batch_used} epochs={args.epochs} imgsz={args.imgsz}")
            model = YOLO(str(args.base_weights))
            model.train(
                data=str(clean_yaml),
                imgsz=args.imgsz,
                batch=batch_used,
                amp=True,
                device=0,
                workers=args.workers,
                epochs=args.epochs,
                patience=args.patience,
                cache=False,
                project=project_dir,
                name=run_name,
                exist_ok=True,
            )
            break
        except torch.cuda.OutOfMemoryError:
            print(f"[WARN] CUDA OOM at batch={batch_used}; clearing cache and retrying...")
            torch.cuda.empty_cache()
            if attempt_batch == 8 or args.batch <= 8:
                raise

    best_pt = Path(project_dir) / run_name / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected trained best.pt at {best_pt}")

    args.weights_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, args.weights_out)
    print(f"[Train YOLO-Seg] Copied best weights -> {args.weights_out}")

    val_model = YOLO(str(args.weights_out))
    val_metrics = val_model.val(
        data=str(clean_yaml),
        imgsz=args.imgsz,
        device=0,
        split="val",
        workers=args.workers,
        verbose=False,
    )

    seg_box_p = float(val_metrics.box.mp)
    seg_box_r = float(val_metrics.box.mr)
    seg_box_map50 = float(val_metrics.box.map50)
    seg_mask_p = float(val_metrics.seg.mp)
    seg_mask_r = float(val_metrics.seg.mr)
    seg_mask_map50 = float(val_metrics.seg.map50)
    seg_mask_map = float(val_metrics.seg.map)

    lat_mean, lat_p95 = benchmark_seg_latency(args.weights_out, imgsz=args.imgsz)

    scene_rows = "\n".join(
        f"| `{sc}` | {tr} | {va} |" for sc, (tr, va) in sorted(per_scene.items())
    )
    md = "\n".join(
        [
            "# RailRakshak YOLO26n-Seg Evaluation Report",
            "",
            f"- **Base Model:** `{args.base_weights.name}` | **Saved Best Weights:** `{args.weights_out}`",
            f"- **Class Filter:** `[0]` (`rail_track` only; non-track obstacle classes excluded)",
            f"- **Training Config:** `imgsz={args.imgsz}`, `batch={batch_used}`, `amp=True`, `epochs={args.epochs}`, `patience={args.patience}`",
            f"- **Dataset Split:** Contiguous 85/15 temporal blocks over the `4,469` labeled images (`fixed_rain` / `fixed_rain_2` excluded due to missing polygon labels)",
            "",
            "## Scene Breakdown",
            "| Scene | Train Images | Val Images |",
            "| :--- | ---: | ---: |",
            scene_rows,
            "",
            "## Validation Metrics (Held-Out Temporal Block Split)",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| **Mask mAP@50** | **{seg_mask_map50:.4f}** |",
            f"| **Mask mAP@50-95** | {seg_mask_map:.4f} |",
            f"| **Mask Precision** | {seg_mask_p:.4f} |",
            f"| **Mask Recall** | {seg_mask_r:.4f} |",
            f"| **Box mAP@50** | {seg_box_map50:.4f} |",
            f"| **Box Precision / Recall** | {seg_box_p:.4f} / {seg_box_r:.4f} |",
            "",
            "## Single-Frame FP16 Refresh Latency (RTX 3060, Amortized Every 60s)",
            f"- **Mean:** **`{lat_mean:.2f} ms`** | **P95:** `{lat_p95:.2f} ms`",
            "",
        ]
    )
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(md, encoding="utf-8")

    print(
        f"\n=== RAILRAKSHAK SEG VALIDATION ===\n"
        f"Mask mAP@50={seg_mask_map50:.4f} | Mask mAP@50-95={seg_mask_map:.4f} | "
        f"Mask P/R={seg_mask_p:.4f}/{seg_mask_r:.4f} | FP16 Refresh Latency={lat_mean:.2f} ms"
    )


if __name__ == "__main__":
    main()
