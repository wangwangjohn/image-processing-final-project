# ablation_study.py
# Option A: evaluation-threshold ablation (NMS IoU sweep + optional conf sweep)
# Works with Ultralytics YOLOv8 Python API.

from __future__ import annotations
from pathlib import Path
from datetime import datetime
import json

try:
    import pandas as pd
except Exception:
    pd = None  # fallback later

from ultralytics import YOLO


# -----------------------
# PATHS (defaults are relative to the project; override with command-line arguments)
# -----------------------
HERE = Path(__file__).resolve().parent
RGB_WEIGHTS  = str(HERE / "runs" / "yolov8n_rgb" / "weights" / "best.pt")     # E1 model weights (trained on RGB)
RHAT_WEIGHTS = str(HERE / "runs" / "yolov8n_rhat" / "weights" / "best.pt")    # E3 model weights (trained on R_hat)

RGB_DATA_YAML  = str(HERE.parent / "dataset" / "sun2d_yolo_noempty" / "data.yaml")
RHAT_DATA_YAML = str(HERE.parent / "dataset" / "sun2d_yolo_noempty_Rhat" / "data.yaml")

# Output folder for CSV logs
OUT_DIR = HERE / "runs" / "ablation_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Eval settings
IMG_SIZE = 640
DEVICE = "cpu"      # GPU id (e.g. 0) or "cpu"; override with --device
WORKERS = 0

# Ablation grids (keep small if deadline is close)
IOU_SWEEP = [0.5, 0.6, 0.7, 0.8]                 # NMS IoU threshold
CONF_SWEEP = [0.001, 0.05, 0.10, 0.25]           # confidence threshold
DEFAULT_IOU = 0.7
DEFAULT_CONF = 0.001

# Which split(s) to evaluate
SPLITS = ["val"]     # keep "val" for fastest; add "test" if you want


def _extract_metrics(metrics_obj) -> dict:
    """Pull the common numbers we want into a flat dict."""
    d = metrics_obj.results_dict
    # keys look like: metrics/precision(B), metrics/recall(B), metrics/mAP50(B), metrics/mAP50-95(B)
    out = {
        "P": float(d.get("metrics/precision(B)", float("nan"))),
        "R": float(d.get("metrics/recall(B)", float("nan"))),
        "mAP50": float(d.get("metrics/mAP50(B)", float("nan"))),
        "mAP50_95": float(d.get("metrics/mAP50-95(B)", float("nan"))),
        "fitness": float(d.get("fitness", float("nan"))),
        # extra convenient values that exist on metrics.box
        "mAP75": float(getattr(metrics_obj.box, "map75", float("nan"))),
    }
    return out


def run_val_once(
    model: YOLO,
    data_yaml: str,
    split: str,
    conf: float,
    iou: float,
    project: str,
    name: str,
) -> dict:
    """Run one Ultralytics val() call and return a row dict."""
    m = model.val(
        data=data_yaml,
        split=split,
        imgsz=IMG_SIZE,
        conf=conf,
        iou=iou,          # NMS IoU threshold in Ultralytics val()
        plots=False,      # keep False to avoid generating tons of plots for sweeps
        workers=WORKERS,
        device=DEVICE,
        project=project,
        name=name,
        verbose=False,
    )
    row = _extract_metrics(m)
    return row


def sweep_iou(
    tag: str,
    weights: str,
    data_yaml: str,
    split: str,
    conf_fixed: float = DEFAULT_CONF,
    ious: list[float] = IOU_SWEEP,
) -> list[dict]:
    model = YOLO(weights)
    rows = []
    for iou in ious:
        run_name = f"{tag}_{split}_iou{str(iou).replace('.','p')}_conf{str(conf_fixed).replace('.','p')}"
        row = run_val_once(
            model=model,
            data_yaml=data_yaml,
            split=split,
            conf=conf_fixed,
            iou=iou,
            project=str(OUT_DIR / "iou_sweep"),
            name=run_name,
        )
        rows.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model_tag": tag,
            "weights": weights,
            "data_yaml": data_yaml,
            "split": split,
            "ablation": "iou_sweep",
            "conf": conf_fixed,
            "iou": iou,
            **row,
        })
        print(f"[{tag} | {split}] iou={iou:.2f} conf={conf_fixed:.3f} -> mAP50-95={row['mAP50_95']:.4f}, P={row['P']:.4f}, R={row['R']:.4f}")
    return rows


def sweep_conf(
    tag: str,
    weights: str,
    data_yaml: str,
    split: str,
    iou_fixed: float = DEFAULT_IOU,
    confs: list[float] = CONF_SWEEP,
) -> list[dict]:
    model = YOLO(weights)
    rows = []
    for conf in confs:
        run_name = f"{tag}_{split}_iou{str(iou_fixed).replace('.','p')}_conf{str(conf).replace('.','p')}"
        row = run_val_once(
            model=model,
            data_yaml=data_yaml,
            split=split,
            conf=conf,
            iou=iou_fixed,
            project=str(OUT_DIR / "conf_sweep"),
            name=run_name,
        )
        rows.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model_tag": tag,
            "weights": weights,
            "data_yaml": data_yaml,
            "split": split,
            "ablation": "conf_sweep",
            "conf": conf,
            "iou": iou_fixed,
            **row,
        })
        print(f"[{tag} | {split}] iou={iou_fixed:.2f} conf={conf:.3f} -> mAP50-95={row['mAP50_95']:.4f}, P={row['P']:.4f}, R={row['R']:.4f}")
    return rows


def save_rows(rows: list[dict], out_csv: Path, out_json: Path | None = None):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if pd is not None:
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print("Wrote CSV:", out_csv)
    else:
        # minimal CSV fallback
        keys = sorted({k for r in rows for k in r.keys()})
        with out_csv.open("w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for r in rows:
                f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
        print("Wrote CSV (no pandas):", out_csv)

    if out_json is not None:
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print("Wrote JSON:", out_json)


def main(do_conf_sweep: bool = True):
    all_rows = []

    for split in SPLITS:
        # --- IoU sweep (fixed conf) ---
        all_rows += sweep_iou("E1_RGB", RGB_WEIGHTS, RGB_DATA_YAML, split, conf_fixed=DEFAULT_CONF, ious=IOU_SWEEP)
        all_rows += sweep_iou("E3_Rhat", RHAT_WEIGHTS, RHAT_DATA_YAML, split, conf_fixed=DEFAULT_CONF, ious=IOU_SWEEP)

        # --- Conf sweep (fixed iou) ---
        if do_conf_sweep:
            all_rows += sweep_conf("E1_RGB", RGB_WEIGHTS, RGB_DATA_YAML, split, iou_fixed=DEFAULT_IOU, confs=CONF_SWEEP)
            all_rows += sweep_conf("E3_Rhat", RHAT_WEIGHTS, RHAT_DATA_YAML, split, iou_fixed=DEFAULT_IOU, confs=CONF_SWEEP)

    save_rows(
        all_rows,
        out_csv=OUT_DIR / "ablation_optionA_sweep.csv",
        out_json=OUT_DIR / "ablation_optionA_sweep.json",
    )


def _parse_args():
    import argparse
    p = argparse.ArgumentParser(description="Evaluation-threshold ablation (NMS IoU / confidence sweeps).")
    p.add_argument("--rgb_weights", default=RGB_WEIGHTS)
    p.add_argument("--rhat_weights", default=RHAT_WEIGHTS)
    p.add_argument("--rgb_data", default=RGB_DATA_YAML)
    p.add_argument("--rhat_data", default=RHAT_DATA_YAML)
    p.add_argument("--device", default=str(DEVICE), help="e.g. 0 or cpu")
    p.add_argument("--splits", nargs="+", default=SPLITS, choices=["val", "test"])
    p.add_argument("--no_conf_sweep", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    a = _parse_args()
    RGB_WEIGHTS, RHAT_WEIGHTS = a.rgb_weights, a.rhat_weights
    RGB_DATA_YAML, RHAT_DATA_YAML = a.rgb_data, a.rhat_data
    DEVICE = int(a.device) if a.device.isdigit() else a.device
    SPLITS = a.splits
    main(do_conf_sweep=not a.no_conf_sweep)
