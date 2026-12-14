"""
prepare_data.py - Convert the SUN RGB-D 2D Kaggle export (archive/MYSUN) to a YOLO dataset.

Pipeline (same as the previous-year report, Sec. 3.1):
  1. parse info.json (bbox = [x, y, w, h] in pixels)
  2. count class frequencies and keep the top-K classes (K = 12)
  3. random 80/10/10 split of ALL images (seed = 42)
  4. write YOLO labels (class cx cy w h, normalized) and copy images
  5. drop images that have no box of the selected classes ("noempty" dataset)
  6. write data.yaml and a dataset_stats.json

Usage (from the codes/ folder):
  python prepare_data.py
  python prepare_data.py --src ../archive/MYSUN --out ../dataset/sun2d_yolo_noempty
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image


def build_argparser() -> argparse.ArgumentParser:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="SUN RGB-D 2D export -> YOLO format")
    p.add_argument("--src", type=str, default=str(here.parent / "archive" / "MYSUN"),
                   help="Folder containing info.json and image/")
    p.add_argument("--out", type=str, default=str(here.parent / "dataset" / "sun2d_yolo_noempty"))
    p.add_argument("--topk", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1))
    p.add_argument("--subset", type=int, nargs=3, default=None, metavar=("TRAIN", "VAL", "TEST"),
                   help="keep only this many (non-empty) images per split, e.g. --subset 500 150 150 (CPU-friendly mini dataset)")
    p.add_argument("--min_side", type=float, default=2.0, help="drop boxes thinner than this (pixels)")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    src = Path(args.src)
    out = Path(args.out)

    items = json.loads((src / "info.json").read_text(encoding="utf-8"))
    print(f"images in info.json: {len(items)}")

    counts = Counter(a["classname"] for it in items for a in it["annotations"])
    print(f"unique classes: {len(counts)}, boxes: {sum(counts.values())}")
    classes = [c for c, _ in counts.most_common(args.topk)]
    cid = {c: i for i, c in enumerate(classes)}
    print("selected classes:", classes)

    # random split over all images
    idx = list(range(len(items)))
    random.Random(args.seed).shuffle(idx)
    n = len(idx)
    n_tr = int(round(n * args.ratios[0]))
    n_va = int(round(n * args.ratios[1]))
    split_of = {}
    for k, i in enumerate(idx):
        split_of[i] = "train" if k < n_tr else ("val" if k < n_tr + n_va else "test")

    for s in ("train", "val", "test"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)

    kept = Counter()
    limit = dict(zip(("train", "val", "test"), args.subset)) if args.subset else None
    n_img = Counter()
    n_empty = Counter()
    box_cnt = {s: Counter() for s in ("train", "val", "test")}

    for i, it in enumerate(items):
        split = split_of[i]
        if limit is not None and kept[split] >= limit[split]:
            continue
        img_path = src / it["image"]
        if not img_path.exists():
            print("missing image:", img_path)
            continue
        with Image.open(img_path) as im:
            W, H = im.size

        lines = []
        for a in it["annotations"]:
            name = a["classname"]
            if name not in cid:
                continue
            x, y, w, h = a["bbox"]
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(W), x + w), min(float(H), y + h)
            if min(x2 - x1, y2 - y1) < args.min_side:
                continue
            cx, cy = (x1 + x2) / (2 * W), (y1 + y2) / (2 * H)
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            lines.append(f"{cid[name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            box_cnt[split][name] += 1

        n_img[split] += 1
        if not lines:
            n_empty[split] += 1
            for name in [a["classname"] for a in it["annotations"] if a["classname"] in cid]:
                pass  # boxes of this image were all degenerate; nothing to count
            continue  # "noempty": skip images without selected-class boxes

        kept[split] += 1
        stem = img_path.stem
        shutil.copy2(img_path, out / "images" / split / img_path.name)
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    data = {
        "path": str(out.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": {i: c for i, c in enumerate(classes)},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    stats = {
        "classes": classes,
        "images_before_filter": dict(n_img),
        "removed_empty": dict(n_empty),
        "images_final": {s: n_img[s] - n_empty[s] for s in n_img},
        "boxes_per_class": {s: dict(box_cnt[s]) for s in box_cnt},
    }
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("images_before_filter", "removed_empty", "images_final")}, indent=2))
    print("wrote:", out / "data.yaml")


if __name__ == "__main__":
    main()
