"""
eval.py - Evaluate a trained YOLOv8 model on val and test splits.

Assignment requirements addressed: fileciteturn3file2L28-L31
- Load validation + test data and run inference
- Implement performance evaluation
- Save/print metrics and generate plots

Typical usage:
  python eval.py --weights runs/yolov8n_rgb/weights/best.pt --data path/to/data.yaml --name rgb
  python eval.py --weights runs/yolov8n_rhat/weights/best.pt --data path/to/rhat/data.yaml --name rhat

If your data.yaml has no 'test:' entry, you can pass --test_images to add one temporarily.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Union

import yaml
from ultralytics import YOLO


def _parse_device(device_str: Optional[str]) -> Optional[Union[int, str]]:
    if device_str is None or str(device_str).strip() == "":
        return None
    s = str(device_str).strip()
    return int(s) if s.isdigit() else s


def _ensure_test_split(data_yaml: Path, test_images: Optional[str]) -> Path:
    """Return a YAML path that contains a valid 'test:' split (may be the original)."""
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    has_test = ("test" in data) and (data["test"] not in (None, ""))

    if has_test:
        return data_yaml

    if test_images is None:
        # No test split and user didn't provide test images; return original
        return data_yaml

    # Create a temporary YAML with test split
    tmp = data_yaml.with_name(data_yaml.stem + "_with_test.yaml")
    data2 = dict(data)
    data2["test"] = str(test_images)
    tmp.write_text(yaml.safe_dump(data2, sort_keys=False), encoding="utf-8")
    return tmp


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate YOLOv8 on val/test and export metrics.")
    p.add_argument("--weights", type=str, required=True, help="Path to trained weights, e.g., .../best.pt")
    p.add_argument("--data", type=str, required=True, help="Path to YOLO data.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default=None, help="e.g., 0 or 'cpu'")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--plots", action="store_true", default=True)
    p.add_argument("--project", type=str, default="runs/eval")
    p.add_argument("--name", type=str, default="experiment")
    p.add_argument("--test_images", type=str, default=None, help="Optional images/test folder if YAML lacks test split.")
    return p


def _metrics_to_dict(m) -> dict:
    """Extract a compact metrics dict from Ultralytics metrics object."""
    d = {}
    # results_dict is usually present
    if hasattr(m, "results_dict") and isinstance(m.results_dict, dict):
        d.update(m.results_dict)

    # Add common accessors
    try:
        d["mAP50-95"] = float(m.box.map)
        d["mAP50"] = float(m.box.map50)
        d["mAP75"] = float(m.box.map75)
    except Exception:
        pass
    return d


def main() -> None:
    args = build_argparser().parse_args()
    device = _parse_device(args.device)

    data_yaml_path = Path(args.data)
    data_yaml_for_test = _ensure_test_split(data_yaml_path, args.test_images)

    model = YOLO(args.weights)
    print("Loaded:", args.weights)

    out_dir = Path(args.project) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- VAL ---
    metrics_val = model.val(
        data=str(data_yaml_path),
        split="val",
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        plots=bool(args.plots),
        workers=args.workers,
        device=device,
        project=args.project,
        name=args.name + "_val",
    )
    val_dict = _metrics_to_dict(metrics_val)
    (out_dir / "metrics_val.json").write_text(json.dumps(val_dict, indent=2), encoding="utf-8")
    print("\nVAL metrics:\n", json.dumps(val_dict, indent=2))

    # --- TEST (only meaningful if YAML has test or test_images provided) ---
    data_test_loaded = yaml.safe_load(Path(data_yaml_for_test).read_text(encoding="utf-8"))
    has_test = ("test" in data_test_loaded) and (data_test_loaded["test"] not in (None, ""))

    if has_test:
        metrics_test = model.val(
            data=str(data_yaml_for_test),
            split="test",
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            plots=bool(args.plots),
            workers=args.workers,
            device=device,
            project=args.project,
            name=args.name + "_test",
        )
        test_dict = _metrics_to_dict(metrics_test)
        (out_dir / "metrics_test.json").write_text(json.dumps(test_dict, indent=2), encoding="utf-8")
        print("\nTEST metrics:\n", json.dumps(test_dict, indent=2))
    else:
        print("\nNOTE: No test split found in data.yaml and --test_images not provided.")
        print("      Only validation evaluation was run.")


if __name__ == "__main__":
    main()
