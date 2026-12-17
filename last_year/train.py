"""
train.py - Train YOLOv8 for this project (E1 RGB or E3 Rhat).

Assignment requirements addressed:
- Load data and train the model.
- Visualize and report training loss and validation loss.
- Report training hyper-parameters.

Typical usage:
  python train.py --model yolov8n.pt --data path/to/data.yaml --name yolov8n_rgb
  python train.py --model yolov8n.pt --data path/to/rhat/data.yaml --name yolov8n_rhat

Notes:
- Ultralytics writes logs/results to runs/<name> by default. We also export a loss plot from results.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

from ultralytics import YOLO


def _parse_device(device_str: Optional[str]) -> Optional[Union[int, str]]:
    if device_str is None or str(device_str).strip() == "":
        return None
    s = str(device_str).strip()
    return int(s) if s.isdigit() else s


def _find_results_csv(save_dir: Path) -> Optional[Path]:
    # Ultralytics writes results.csv in the run directory
    p = save_dir / "results.csv"
    if p.exists():
        return p
    # fallback: search
    hits = list(save_dir.glob("**/results.csv"))
    return hits[0] if hits else None


def _plot_losses(results_csv: Path, out_png: Path) -> None:
    """
    Plot training/validation losses from Ultralytics results.csv.
    Handles common YOLOv8 columns:
      train/box_loss, train/cls_loss, train/dfl_loss
      val/box_loss,   val/cls_loss,   val/dfl_loss
    """
    import csv
    import matplotlib.pyplot as plt

    with results_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        print("WARNING: results.csv is empty:", results_csv)
        return

    def col_exists(name: str) -> bool:
        return name in rows[0] and rows[0][name] is not None

    epochs = list(range(1, len(rows) + 1))

    train_cols = [c for c in ("train/box_loss", "train/cls_loss", "train/dfl_loss") if col_exists(c)]
    val_cols = [c for c in ("val/box_loss", "val/cls_loss", "val/dfl_loss") if col_exists(c)]

    def sum_cols(cols):
        s = []
        for r in rows:
            total = 0.0
            ok = False
            for c in cols:
                v = r.get(c, "")
                if v is None or str(v).strip() == "":
                    continue
                total += float(v)
                ok = True
            s.append(total if ok else float("nan"))
        return s

    train_loss = sum_cols(train_cols) if train_cols else None
    val_loss = sum_cols(val_cols) if val_cols else None

    plt.figure()
    if train_loss is not None:
        plt.plot(epochs, train_loss, label="train_loss(sum)")
    if val_loss is not None:
        plt.plot(epochs, val_loss, label="val_loss(sum)")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title("Training/Validation Loss")
    plt.legend()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved loss plot:", out_png)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train YOLOv8 and export loss curves.")
    p.add_argument("--model", type=str, default="yolov8n.pt", help="Model name or path to weights.")
    p.add_argument("--data", type=str, required=True, help="Path to YOLO data.yaml.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default=None, help="e.g., 0 or 'cpu'")
    p.add_argument("--optimizer", type=str, default="Adam")
    p.add_argument("--lr0", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True,
                   help="use pretrained weights (use --no-pretrained to train from scratch)")
    p.add_argument("--fraction", type=float, default=1.0, help="fraction of the training set to use (for quick tests)")
    p.add_argument("--project", type=str, default="runs")
    p.add_argument("--name", type=str, default="yolov8n_experiment")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    device = _parse_device(args.device)

    hparams: Dict[str, Any] = {
        "model": args.model,
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": device,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "patience": args.patience,
        "workers": args.workers,
        "pretrained": bool(args.pretrained),
        "seed": args.seed,
        "fraction": args.fraction,
        "project": args.project,
        "name": args.name,
    }
    print("Hyperparameters:\n", json.dumps(hparams, indent=2))

    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        optimizer=args.optimizer,
        lr0=args.lr0,
        patience=args.patience,
        workers=args.workers,
        pretrained=bool(args.pretrained),
        project=args.project,
        name=args.name,
        seed=args.seed,
        fraction=args.fraction,
        verbose=True,
    )

    # Determine save_dir robustly
    save_dir = None
    # Newer Ultralytics: results may have save_dir attribute
    if hasattr(results, "save_dir"):
        try:
            save_dir = Path(results.save_dir)
        except Exception:
            save_dir = None
    if save_dir is None and hasattr(model, "trainer") and getattr(model.trainer, "save_dir", None):
        save_dir = Path(model.trainer.save_dir)
    if save_dir is None:
        save_dir = Path(args.project) / args.name

    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "hyperparams.json").write_text(json.dumps(hparams, indent=2), encoding="utf-8")

    results_csv = _find_results_csv(save_dir)
    if results_csv is None:
        print("WARNING: Could not find results.csv under:", save_dir)
        print("Ultralytics still saved training artifacts; check the run folder.")
        return

    _plot_losses(results_csv, save_dir / "loss_curve.png")


if __name__ == "__main__":
    main()
