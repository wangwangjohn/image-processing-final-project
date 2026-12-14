"""
model.py - YOLOv8 model wrapper for this project.

This file provides a thin, explicit "forward workflow" wrapper around Ultralytics YOLOv8:
1) Input image(s) -> preprocessing (handled by Ultralytics)
2) Model forward pass (handled by Ultralytics)
3) Post-processing (NMS) + results parsing (we parse Results -> boxes)

Why a wrapper?
- The assignment requires a `model.py` that implements the detailed workflow. We use Ultralytics as the
  backbone, and expose the forward/inference workflow in a clear, testable interface.

Typical usage:
  python model.py --weights yolov8n.pt --data path/to/data.yaml --verify --image path/to/sample.jpg
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import yaml
from ultralytics import YOLO


PathLike = Union[str, Path]


@dataclass
class Detection:
    """A single detection in xyxy pixel coordinates."""
    cls_id: int
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float


class YoloDetector:
    """
    A small wrapper around Ultralytics YOLO.

    - forward() exposes an explicit inference workflow
    - verify() runs sanity checks for implementation correctness
    """

    def __init__(self, weights_or_model: PathLike, device: Optional[Union[int, str]] = None) -> None:
        self.weights_or_model = str(weights_or_model)
        self.device = device
        self.model = YOLO(self.weights_or_model)

    # -------------------------
    # Forward / inference
    # -------------------------
    def forward(
        self,
        images: Union[PathLike, Sequence[PathLike]],
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.7,
        max_det: int = 300,
        verbose: bool = False,
    ) -> List[List[Detection]]:
        """
        Run inference (forward) and return parsed detections.

        Returns:
            A list per image, each containing Detection objects.
        """
        # (1) preprocess + (2) forward + (3) postprocess are done internally by Ultralytics
        results = self.model.predict(
            source=[str(p) for p in images] if isinstance(images, (list, tuple)) else str(images),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            device=self.device,
            verbose=verbose,
            save=True,
            project="results",
            name="detection",
            exist_ok=True,
        )

        parsed: List[List[Detection]] = []
        for r in results:
            dets: List[Detection] = []
            if r.boxes is None or len(r.boxes) == 0:
                parsed.append(dets)
                continue

            # r.boxes.xyxy: (N, 4), r.boxes.conf: (N,), r.boxes.cls: (N,)
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
                dets.append(Detection(cls_id=int(k), conf=float(c), x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)))
            parsed.append(dets)

        return parsed

    # -------------------------
    # Verification / sanity check
    # -------------------------
    def verify(
        self,
        data_yaml: Optional[PathLike] = None,
        image: Optional[PathLike] = None,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.7,
        out_json: Optional[PathLike] = None,
    ) -> Dict[str, Any]:
        """
        A lightweight verification routine:
        - checks that data.yaml can be parsed (if provided)
        - runs one forward pass on a sample image (if provided)
        - validates that predicted boxes are well-formed (x1<x2, y1<y2)
        - optionally writes a JSON summary to disk

        Note: This complements (not replaces) report-side verification (qualitative overlays, etc.).
        """
        summary: Dict[str, Any] = {"weights": self.weights_or_model, "device": self.device}

        if data_yaml is not None:
            data = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
            names = data.get("names", None)
            nc = data.get("nc", None)
            summary["data_yaml"] = str(data_yaml)
            summary["num_classes_nc"] = nc
            summary["num_classes_names"] = len(names) if isinstance(names, (list, dict)) else None

        if image is not None:
            preds = self.forward(image, imgsz=imgsz, conf=conf, iou=iou)
            dets = preds[0] if preds else []
            summary["verify_image"] = str(image)
            summary["num_detections"] = len(dets)

            bad = 0
            for d in dets:
                if not (d.x1 < d.x2 and d.y1 < d.y2):
                    bad += 1
            summary["bad_boxes"] = bad

            # store a few detections for quick inspection
            preview = []
            for d in dets[:10]:
                preview.append(
                    {"cls_id": d.cls_id, "conf": d.conf, "xyxy": [d.x1, d.y1, d.x2, d.y2]}
                )
            summary["preview"] = preview

        if out_json is not None:
            out_path = Path(out_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return summary


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="YOLOv8 model wrapper + simple verification.")
    p.add_argument("--weights", type=str, default="yolov8n.pt", help="Model name (e.g., yolov8n.pt) or weights path.")
    p.add_argument("--device", type=str, default=None, help="Device id (e.g., 0) or 'cpu'. Leave empty for Ultralytics default.")
    p.add_argument("--data", type=str, default=None, help="Path to YOLO data.yaml (optional).")
    p.add_argument("--image", type=str, default=None, help="A sample image path for verify().")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--verify", action="store_true", help="Run verification.")
    p.add_argument("--out_json", type=str, default=None, help="Optional path to write verification summary JSON.")
    return p


def main() -> None:
    args = build_argparser().parse_args()

    # Parse device: allow "0" -> int 0, "cpu" stays str, None stays None
    device: Optional[Union[int, str]]
    if args.device is None or str(args.device).strip() == "":
        device = None
    else:
        s = str(args.device).strip()
        device = int(s) if s.isdigit() else s

    det = YoloDetector(args.weights, device=device)

    if args.verify:
        summary = det.verify(
            data_yaml=args.data,
            image=args.image,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            out_json=args.out_json,
        )
        print(json.dumps(summary, indent=2))
    else:
        print("Loaded model:", args.weights)
        print("Tip: run with --verify --image path/to/img.jpg")


if __name__ == "__main__":
    main()
