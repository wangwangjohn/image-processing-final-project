"""
split_soft_hard_shading.py - Split a Hypersim YOLO dataset (with gt_illumination/)
into `soft` and `hard` shading subsets using Ground Truth diffuse illumination S.

Method:
  - Loads each frame's GT `diffuse_illumination.jpg` (S), converts to luminance Y in [0, 1],
    resizes to 256x192 (suppresses JPEG micro-noise), and computes log-shading gradient
    magnitude: g = ||grad(log(Y + eps))|| with eps = 0.05.
  - Because hard cast shadows create sharp multiplicative steps in S, they produce large
    high-percentile values in ||grad(log S)||, whereas soft ambient/area-light shading
    varies smoothly everywhere.
  - Uses the 98th percentile of g (`grad_p98`) as `hardness_score`.
  - Computes the split threshold on the `train` split (default: median, --quantile 0.5)
    and applies that same threshold to `train`, `val`, and `test`.
  - Uses OS hardlinks (os.link) with copy fallback so zero extra disk space is consumed.

Usage (from this_year/):
  python split_soft_hard_shading.py --src ../dataset/hypersim_sparse_yolo
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


def compute_shading_metrics(illum_path: Path, eps: float = 0.05) -> dict[str, float]:
    """Compute shading hardness metrics from GT diffuse_illumination.jpg."""
    with Image.open(illum_path) as im:
        im = im.convert("RGB").resize((256, 192), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0

    # Luminance Y in [0, 1]
    y = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    log_y = np.log(y + eps)

    # Central differences for interior pixels
    gx = 0.5 * (log_y[1:-1, 2:] - log_y[1:-1, :-2])
    gy = 0.5 * (log_y[2:, 1:-1] - log_y[:-2, 1:-1])
    g = np.sqrt(gx * gx + gy * gy)

    p98 = float(np.percentile(g, 98))
    p95 = float(np.percentile(g, 95))
    mean_g = float(g.mean())
    contrast = float(np.percentile(y, 95) - np.percentile(y, 5))
    return {
        "hardness_score": p98,
        "grad_p95": p95,
        "grad_mean": mean_g,
        "contrast_p95_p05": contrast,
    }


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_argparser() -> argparse.ArgumentParser:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Split Hypersim YOLO dataset into soft vs hard shading")
    p.add_argument("--src", type=str, default=str(here.parent / "dataset" / "hypersim_sparse_yolo"))
    p.add_argument("--out_soft", type=str, default=str(here.parent / "dataset" / "hypersim_soft_yolo"))
    p.add_argument("--out_hard", type=str, default=str(here.parent / "dataset" / "hypersim_hard_yolo"))
    p.add_argument("--quantile", type=float, default=0.5,
                   help="Train-split quantile separating soft (<= q) from hard (> q)")
    p.add_argument("--threshold", type=float, default=None,
                   help="Optional explicit hardness_score threshold (overrides --quantile)")
    p.add_argument("--exact_splits", type=int, nargs=3, default=None, metavar=("TRAIN", "VAL", "TEST"),
                   help="Exact image count per split for EACH bucket (takes N softest & N hardest, dropping ambiguous middle)")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    src = Path(args.src)
    out_soft = Path(args.out_soft)
    out_hard = Path(args.out_hard)

    data_yaml = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    names = data_yaml["names"]
    nc = int(data_yaml.get("nc", len(names)))

    tasks = []
    for sp in ("train", "val", "test"):
        img_dir = src / "images" / sp
        if not img_dir.exists():
            continue
        for img_p in sorted(img_dir.glob("*.jpg")):
            stem = img_p.stem
            illum_p = src / "gt_illumination" / sp / f"{stem}.jpg"
            lab_p = src / "labels" / sp / f"{stem}.txt"
            if illum_p.exists() and lab_p.exists():
                tasks.append((sp, stem, illum_p))

    def _score_one(item):
        sp, stem, illum_p = item
        return {"split": sp, "stem": stem, **compute_shading_metrics(illum_p)}

    with ThreadPoolExecutor(max_workers=8) as ex:
        records = list(ex.map(_score_one, tasks))

    if not records:
        raise SystemExit(f"No images with gt_illumination found under {src}")

    train_scores = [r["hardness_score"] for r in records if r["split"] == "train"]
    if args.exact_splits is not None:
        split_targets = dict(zip(("train", "val", "test"), args.exact_splits))
        thresh = None
        for sp in ("train", "val", "test"):
            sp_recs = [r for r in records if r["split"] == sp]
            sp_recs.sort(key=lambda r: (r["hardness_score"], r["stem"]))
            n_req = split_targets[sp]
            if len(sp_recs) < 2 * n_req:
                raise SystemExit(
                    f"Split '{sp}' only has {len(sp_recs)} images, cannot pick {n_req} soft + {n_req} hard!"
                )
            for idx, r in enumerate(sp_recs):
                if idx < n_req:
                    r["shading_type"] = "soft"
                elif idx >= len(sp_recs) - n_req:
                    r["shading_type"] = "hard"
                else:
                    r["shading_type"] = "reserved"
            soft_max = sp_recs[n_req - 1]["hardness_score"]
            hard_min = sp_recs[len(sp_recs) - n_req]["hardness_score"]
            print(f"Split {sp}: {len(sp_recs)} total -> {n_req} soft (<= {soft_max:.4f}), "
                  f"{n_req} hard (>= {hard_min:.4f}), {len(sp_recs) - 2*n_req} reserved", flush=True)
    else:
        if args.threshold is not None:
            thresh = float(args.threshold)
        else:
            base = train_scores if train_scores else [r["hardness_score"] for r in records]
            thresh = float(np.quantile(base, args.quantile))
        for r in records:
            r["shading_type"] = "soft" if r["hardness_score"] <= thresh else "hard"
        print(f"Scored {len(records)} images. Soft/Hard threshold (hardness_score): {thresh:.4f}", flush=True)

    # Clean/prepare output directories
    for out_dir in (out_soft, out_hard):
        for sub in ("images", "labels", "gt_reflectance", "gt_illumination"):
            d = out_dir / sub
            if d.exists():
                shutil.rmtree(d)
        for sp in ("train", "val", "test"):
            (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
            (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)
            if (src / "gt_reflectance" / sp).exists():
                (out_dir / "gt_reflectance" / sp).mkdir(parents=True, exist_ok=True)
            if (src / "gt_illumination" / sp).exists():
                (out_dir / "gt_illumination" / sp).mkdir(parents=True, exist_ok=True)

    counts = {"soft": Counter(), "hard": Counter(), "reserved": Counter()}
    for r in records:
        sp = r["split"]
        stem = r["stem"]
        bucket = r["shading_type"]
        counts[bucket][sp] += 1
        if bucket not in ("soft", "hard"):
            continue
        dst_root = out_soft if bucket == "soft" else out_hard

        link_or_copy(src / "images" / sp / f"{stem}.jpg", dst_root / "images" / sp / f"{stem}.jpg")
        link_or_copy(src / "labels" / sp / f"{stem}.txt", dst_root / "labels" / sp / f"{stem}.txt")
        for sub in ("gt_reflectance", "gt_illumination"):
            gp = src / sub / sp / f"{stem}.jpg"
            if gp.exists():
                link_or_copy(gp, dst_root / sub / sp / f"{stem}.jpg")

    # Write CSV with all scores
    csv_path = src / "shading_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["split", "stem", "shading_type", "hardness_score", "grad_p95", "grad_mean", "contrast_p95_p05"],
        )
        w.writeheader()
        w.writerows(records)

    # Write data.yaml & stats for soft and hard
    for bucket, out_dir in (("soft", out_soft), ("hard", out_hard)):
        d = {
            "path": ".",
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": nc,
            "names": names,
        }
        (out_dir / "data.yaml").write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")
        st = {
            "shading_type": bucket,
            "threshold": thresh,
            "quantile": args.quantile,
            "images_final": dict(counts[bucket]),
        }
        (out_dir / "dataset_stats.json").write_text(json.dumps(st, indent=2), encoding="utf-8")

    print("Soft shading split:", dict(counts["soft"]), "->", out_soft / "data.yaml")
    print("Hard shading split:", dict(counts["hard"]), "->", out_hard / "data.yaml")
    print("Wrote scores CSV:", csv_path)


if __name__ == "__main__":
    main()
