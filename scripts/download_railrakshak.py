"""Download, extract, and normalize the RailRakshak track-segmentation dataset on D:\\."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import ssl
import sys
import zipfile
from pathlib import Path

# Enforce D:\ disk & cache discipline BEFORE importing huggingface_hub.
REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = REPO_ROOT / ".cache"
TMP_DIR = REPO_ROOT / ".tmp"
HF_CACHE = CACHE_ROOT / "huggingface"
HF_HUB_CACHE = HF_CACHE / "hub"

for directory in (HF_HUB_CACHE, TMP_DIR, REPO_ROOT / "outputs", REPO_ROOT / "datasets" / "railrakshak"):
    directory.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HUB_CACHE))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TEMP", str(TMP_DIR))

import httpx2
import yaml
from huggingface_hub import set_async_client_factory, set_client_factory, snapshot_download
from huggingface_hub.utils._http import (
    async_hf_request_event_hook,
    async_hf_response_event_hook,
    hf_request_event_hook,
)

DATASET_REPO_ID = "sleepysaurus/RailRakshak-Track-Detection-Data"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_EXTS = {".txt"}


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("railrakshak_download")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _safe_extract_zip(zip_path: Path, dest_dir: Path, logger: logging.Logger) -> int:
    dest_resolved = dest_dir.resolve()
    extracted_files = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        for member in members:
            target = (dest_resolved / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise RuntimeError(f"Unsafe zip path detected in {zip_path}: {member.filename}")
        zf.extractall(dest_resolved)
        extracted_files = sum(1 for m in members if not m.is_dir())
    logger.info("Extracted %d files from %s into %s", extracted_files, zip_path.name, dest_resolved)
    return extracted_files


def _find_split_dir(base_dir: Path, split_key: str) -> Path | None:
    aliases = {
        "train": ["train/images", "images/train", "train"],
        "val": ["valid/images", "val/images", "images/val", "images/valid", "valid", "val"],
        "test": ["test/images", "images/test", "test"],
    }
    for rel in aliases.get(split_key, [split_key]):
        cand = (base_dir / rel).resolve()
        if cand.exists() and cand.is_dir():
            if any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in cand.rglob("*")):
                return cand
    return None


def _count_images_and_labels(images_dir: Path) -> tuple[int, int]:
    n_imgs = sum(1 for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    labels_dir = images_dir.parent / "labels" if images_dir.name == "images" else images_dir.parent.parent / "labels" / images_dir.name
    if not labels_dir.exists():
        labels_dir = images_dir
    n_lbls = sum(1 for p in labels_dir.rglob("*") if p.is_file() and p.suffix.lower() in LABEL_EXTS)
    return n_imgs, n_lbls


def _normalize_data_yamls(dataset_root: Path, logger: logging.Logger) -> None:
    yamls = sorted(dataset_root.rglob("data.yaml"))
    if not yamls:
        logger.warning("No data.yaml found under %s", dataset_root)
        return

    for yaml_path in yamls:
        with yaml_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        base_dir = yaml_path.parent.resolve()
        changed = False
        orig_path = cfg.get("path")
        if orig_path is not None and not Path(str(orig_path)).exists():
            cfg["path"] = str(base_dir)
            changed = True
        elif "path" not in cfg:
            cfg["path"] = str(base_dir)
            changed = True

        resolved_base = Path(cfg["path"]) if Path(str(cfg["path"])).is_absolute() else (base_dir / str(cfg["path"])).resolve()
        if not resolved_base.exists():
            cfg["path"] = str(base_dir)
            resolved_base = base_dir
            changed = True

        split_stats: list[str] = []
        for split in ("train", "val", "test"):
            if split not in cfg and split == "val" and _find_split_dir(resolved_base, "val") is not None:
                pass
            val = cfg.get(split)
            target_dir: Path | None = None
            if val:
                cand = Path(str(val))
                if not cand.is_absolute():
                    cand = (resolved_base / cand).resolve()
                if cand.exists() and any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in cand.rglob("*")):
                    target_dir = cand
            if target_dir is None:
                target_dir = _find_split_dir(resolved_base, split)
                if target_dir is not None:
                    cfg[split] = target_dir.relative_to(resolved_base).as_posix()
                    changed = True

            if target_dir is not None:
                n_imgs, n_lbls = _count_images_and_labels(target_dir)
                split_stats.append(f"{split}={n_imgs} imgs / {n_lbls} lbls ({target_dir.relative_to(resolved_base).as_posix()})")

        if changed:
            bak_path = yaml_path.with_suffix(".yaml.bak")
            if not bak_path.exists():
                shutil.copy2(yaml_path, bak_path)
            with yaml_path.open("w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            logger.info("Normalized %s (backup saved to %s)", yaml_path, bak_path.name)
        else:
            logger.info("Verified %s paths already valid", yaml_path)

        logger.info(
            "Dataset summary [%s]: names=%s | %s",
            yaml_path.relative_to(dataset_root),
            cfg.get("names"),
            " | ".join(split_stats) if split_stats else "no splits located",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download RailRakshak dataset from Hugging Face to D:\\.")
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=REPO_ROOT / "datasets" / "railrakshak",
        help="Target dataset folder on D:\\.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep .zip archives after extraction instead of deleting them to save disk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_path = REPO_ROOT / "outputs" / "railrakshak_download.log"
    logger = _setup_logger(log_path)

    local_dir = args.local_dir.resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Starting download of %s -> %s", DATASET_REPO_ID, local_dir)
    logger.info("HF_HOME=%s | TMP=%s", os.environ.get("HF_HOME"), os.environ.get("TMP"))

    # Avoid truststore/pip_system_certs recursion by passing ssl.create_default_context().
    ssl_ctx = ssl.create_default_context()
    set_client_factory(
        lambda: httpx2.Client(
            verify=ssl_ctx,
            event_hooks={"request": [hf_request_event_hook]},
            follow_redirects=True,
            timeout=None,
        )
    )
    set_async_client_factory(
        lambda: httpx2.AsyncClient(
            verify=ssl_ctx,
            event_hooks={
                "request": [async_hf_request_event_hook],
                "response": [async_hf_response_event_hook],
            },
            follow_redirects=True,
            timeout=None,
        )
    )

    downloaded_path = snapshot_download(
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
        local_dir=str(local_dir),
    )
    logger.info("snapshot_download finished at %s", downloaded_path)

    zips = sorted(local_dir.rglob("*.zip"))
    logger.info("Found %d .zip archive(s) to extract", len(zips))
    for zp in zips:
        extracted = _safe_extract_zip(zp, zp.parent, logger)
        if extracted > 0 and not args.keep_zip:
            zp.unlink()
            logger.info("Removed archive %s after verified extraction", zp.name)

    _normalize_data_yamls(local_dir, logger)
    logger.info("RailRakshak download & preparation complete.")


if __name__ == "__main__":
    main()
