"""
plot_e2e_results.py - Generate training curves, per-class AP chart, IoU histogram,
and best-model RGB prediction visualizations for any train_e2e.py run.

Outputs (saved under <run_dir>/plots/):
  - training_curves.png     : Loss (L_det / L_intrinsic) & val mAP50 / mAP50-95 / P / R curves
  - per_class_ap.png        : Per-class test AP50-95 horizontal bar chart (from metrics_test.json)
  - iou_distribution.png    : Matched prediction-vs-GT IoU histogram on test split
  - iou_summary.json        : Mean / median / percentile IoU stats
  - predictions/*.jpg       : Best-model RGB output images (side-by-side GT vs Pred with class/conf/IoU)
  - predictions_grid.png    : 4x4 overview grid of best-model RGB prediction images

Usage (from project root or this_year/):
  python this_year/plot_e2e_results.py --run this_year/runs/soft_rgb_30ep --device 0
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from e2e_model import E2EModel
from train_e2e import _reset_head, xywh2xyxy


def plot_training_curves(csv_path: Path, out_path: Path) -> None:
    epochs, l_det, l_int = [], [], []
    val_ep, map50, map5095, prec, rec = [], [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ep = int(r["epoch"])
            epochs.append(ep)
            l_det.append(float(r["L_det"]))
            l_int.append(float(r["L_intrinsic"]))
            m50 = float(r["mAP50"])
            if not np.isnan(m50):
                val_ep.append(ep)
                map50.append(m50)
                map5095.append(float(r["mAP50-95"]))
                prec.append(float(r["precision"]))
                rec.append(float(r["recall"]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    # Left: Loss
    ax = axes[0]
    ax.plot(epochs, l_det, "-o", markersize=3, label="L_det", color="#1f77b4")
    if any(v > 0 for v in l_int):
        ax.plot(epochs, l_int, "-s", markersize=3, label="L_intrinsic", color="#ff7f0e")
    ax.set_title("Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Right: Validation metrics
    ax = axes[1]
    if val_ep:
        ax.plot(val_ep, map50, "-o", markersize=4, label="mAP@0.5", color="#2ca02c")
        ax.plot(val_ep, map5095, "-s", markersize=4, label="mAP@0.5:0.95", color="#d62728")
        ax.plot(val_ep, prec, "--", alpha=0.75, label="Precision", color="#9467bd")
        ax.plot(val_ep, rec, "--", alpha=0.75, label="Recall", color="#8c564b")
        best_i = int(np.argmax(map5095))
        ax.scatter([val_ep[best_i]], [map5095[best_i]], color="#d62728", s=60, zorder=5)
        ax.annotate(
            f"Best: {map5095[best_i]:.4f} (ep {val_ep[best_i]})",
            xy=(val_ep[best_i], map5095[best_i]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#d62728",
        )
    ax.set_title("Validation Metrics")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_per_class_ap(metrics_path: Path, out_path: Path) -> None:
    if not metrics_path.exists():
        return
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    per_cls = m.get("per_class_AP50-95", {})
    if not per_cls:
        return
    items = sorted(per_cls.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    vals = [v for _, v in items]

    fig, ax = plt.subplots(figsize=(8.5, max(4.0, 0.42 * len(labels))), dpi=150)
    bars = ax.barh(labels, vals, color="#4c78a8")
    for b, v in zip(bars, vals):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, min(1.05, max(vals) + 0.12))
    ax.set_xlabel("AP@0.5:0.95")
    ax.set_title(
        f"Test Per-Class AP@0.5:0.95  (mAP50={m.get('mAP50', 0):.4f}, mAP50-95={m.get('mAP50-95', 0):.4f})"
    )
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def draw_boxes_on_rgb(
    rgb_np: np.ndarray,
    boxes_xyxy: np.ndarray,
    labels: list[str],
    color: tuple[int, int, int],
    title: str,
) -> Image.Image:
    im = Image.fromarray(rgb_np.copy())
    draw = ImageDraw.Draw(im)
    # Top banner
    draw.rectangle([0, 0, im.width, 22], fill=(20, 20, 20))
    draw.text((6, 4), title, fill=(255, 255, 255))
    for (x1, y1, x2, y2), txt in zip(boxes_xyxy, labels):
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        tw = max(40, 6 * len(txt) + 6)
        ty = max(22, y1 - 14)
        draw.rectangle([x1, ty, x1 + tw, ty + 14], fill=color)
        draw.text((x1 + 3, ty + 1), txt, fill=(255, 255, 255))
    return im


@torch.no_grad()
def evaluate_iou_and_render_rgb(
    run_dir: Path,
    data_yaml: Path,
    out_dir: Path,
    device: torch.device,
    conf_vis: float = 0.25,
    iou_nms: float = 0.7,
    n_vis: int = 24,
) -> None:
    from ultralytics.utils.metrics import box_iou
    from ultralytics.utils.nms import non_max_suppression

    ckpt_path = run_dir / "weights" / "best.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"best.pt not found at {ckpt_path}")
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    mode = ck["mode"]
    nc = int(ck["nc"])
    names = {int(k): v for k, v in ck["names"].items()}
    imgsz = int(ck.get("args", {}).get("imgsz", 640))

    model = E2EModel(mode=mode, yolo_size=imgsz).to(device)
    if model.yolo.nc != nc:
        model.yolo = _reset_head(model.yolo, nc, names)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(data.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = data_yaml.parent / root

    test_imgs = sorted((root / "images" / "test").glob("*.jpg"))
    lab_dir = root / "labels" / "test"
    if not test_imgs:
        raise SystemExit(f"No test images found under {root / 'images' / 'test'}")

    vis_indices = set(np.linspace(0, len(test_imgs) - 1, min(n_vis, len(test_imgs))).round().astype(int).tolist())
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    matched_ious: list[float] = []
    grid_tiles: list[Image.Image] = []

    for idx, img_p in enumerate(test_imgs):
        im_orig = Image.open(img_p).convert("RGB").resize((imgsz, imgsz), Image.BILINEAR)
        rgb_np = np.asarray(im_orig)
        x = torch.from_numpy(rgb_np.copy()).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0

        lab_p = lab_dir / f"{img_p.stem}.txt"
        gt_arr = np.loadtxt(lab_p, ndmin=2).astype(np.float32) if lab_p.exists() and lab_p.stat().st_size else np.zeros((0, 5), np.float32)
        gt_cls = torch.from_numpy(gt_arr[:, 0]) if len(gt_arr) else torch.zeros(0)
        gt_xyxy = xywh2xyxy(torch.from_numpy(gt_arr[:, 1:5])) * imgsz if len(gt_arr) else torch.zeros(0, 4)

        out, _ = model(x)
        det = non_max_suppression(out[0], conf_vis, iou_nms, max_det=100)[0].cpu()

        # Match predictions to GT (same class, greedy highest IoU) for IoU statistics
        pred_iou_map: dict[int, float] = {}
        if len(det) and len(gt_xyxy):
            ious = box_iou(gt_xyxy, det[:, :4]) * (gt_cls[:, None] == det[:, 5][None])
            g_idx, d_idx = torch.where(ious > 0)
            if len(g_idx):
                pairs = torch.stack([g_idx, d_idx, ious[g_idx, d_idx]], dim=1).numpy()
                pairs = pairs[pairs[:, 2].argsort()[::-1]]
                used_g, used_d = set(), set()
                for gi, di, val in pairs:
                    gi, di = int(gi), int(di)
                    if gi not in used_g and di not in used_d:
                        used_g.add(gi)
                        used_d.add(di)
                        matched_ious.append(float(val))
                        pred_iou_map[di] = float(val)

        if idx in vis_indices:
            gt_labels = [names.get(int(c), str(int(c))) for c in gt_cls.tolist()]
            gt_im = draw_boxes_on_rgb(
                rgb_np,
                gt_xyxy.numpy() if len(gt_xyxy) else np.zeros((0, 4)),
                gt_labels,
                color=(40, 180, 70),
                title=f"Ground Truth ({len(gt_labels)} objs) - {img_p.stem}",
            )
            pred_labels = []
            for di, row in enumerate(det.numpy()):
                cname = names.get(int(row[5]), str(int(row[5])))
                if di in pred_iou_map:
                    pred_labels.append(f"{cname} {row[4]:.2f} IoU:{pred_iou_map[di]:.2f}")
                else:
                    pred_labels.append(f"{cname} {row[4]:.2f}")
            mean_img_iou = float(np.mean(list(pred_iou_map.values()))) if pred_iou_map else 0.0
            pred_im = draw_boxes_on_rgb(
                rgb_np,
                det[:, :4].numpy() if len(det) else np.zeros((0, 4)),
                pred_labels,
                color=(220, 50, 50),
                title=f"Best Model RGB Pred ({len(det)} dets, mean IoU={mean_img_iou:.2f})",
            )

            # Side-by-side GT | Pred RGB image
            combined = Image.new("RGB", (imgsz * 2, imgsz))
            combined.paste(gt_im, (0, 0))
            combined.paste(pred_im, (imgsz, 0))
            combined.save(pred_dir / f"{img_p.stem}_pred.jpg", quality=92)
            if len(grid_tiles) < 16:
                grid_tiles.append(pred_im.resize((320, 320), Image.BILINEAR))

    # Save 4x4 overview grid of best-model RGB prediction outputs
    if grid_tiles:
        cols = 4
        rows = (len(grid_tiles) + cols - 1) // cols
        grid = Image.new("RGB", (cols * 320, rows * 320), (30, 30, 30))
        for k, tile in enumerate(grid_tiles):
            grid.paste(tile, ((k % cols) * 320, (k // cols) * 320))
        grid.save(out_dir / "predictions_grid.png")

    # Plot IoU histogram + save JSON stats
    iou_arr = np.array(matched_ious, dtype=np.float32)
    iou_stats = {
        "conf_threshold": conf_vis,
        "matched_pairs": int(iou_arr.size),
        "mean_iou": float(iou_arr.mean()) if iou_arr.size else 0.0,
        "median_iou": float(np.median(iou_arr)) if iou_arr.size else 0.0,
        "p25_iou": float(np.percentile(iou_arr, 25)) if iou_arr.size else 0.0,
        "p75_iou": float(np.percentile(iou_arr, 75)) if iou_arr.size else 0.0,
        "pct_iou_ge_050": float((iou_arr >= 0.5).mean()) if iou_arr.size else 0.0,
        "pct_iou_ge_075": float((iou_arr >= 0.75).mean()) if iou_arr.size else 0.0,
    }
    (out_dir / "iou_summary.json").write_text(json.dumps(iou_stats, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    if iou_arr.size:
        ax.hist(iou_arr, bins=np.linspace(0, 1, 26), color="#4c78a8", edgecolor="white", alpha=0.85)
        ax.axvline(iou_stats["mean_iou"], color="#d62728", linestyle="--", linewidth=1.8,
                   label=f"Mean IoU = {iou_stats['mean_iou']:.3f}")
        ax.axvline(iou_stats["median_iou"], color="#2ca02c", linestyle=":", linewidth=1.8,
                   label=f"Median IoU = {iou_stats['median_iou']:.3f}")
        ax.legend()
    ax.set_title(f"Matched Prediction-GT IoU Distribution (Test Split, conf >= {conf_vis})")
    ax.set_xlabel("IoU")
    ax.set_ylabel("Matched Object Count")
    ax.set_xlim(0, 1.0)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "iou_distribution.png")
    plt.close(fig)
    print("IoU summary:", json.dumps(iou_stats, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot loss, mAP, IoU, and best-model RGB predictions.")
    ap.add_argument("--run", required=True, help="Path to train_e2e.py run folder (e.g. this_year/runs/soft_rgb_30ep)")
    ap.add_argument("--data", default=None, help="Optional data.yaml override (default: read from args.json)")
    ap.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for RGB predictions & IoU")
    ap.add_argument("--n_vis", type=int, default=24, help="Number of test RGB images to render")
    ap.add_argument("--device", default="0", help="'cpu' or GPU index")
    a = ap.parse_args()

    run_dir = Path(a.run).resolve()
    out_dir = run_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.data is not None:
        data_yaml = Path(a.data).resolve()
    else:
        args_json = json.loads((run_dir / "args.json").read_text(encoding="utf-8"))
        data_yaml = Path(args_json["data"])
        if not data_yaml.is_absolute():
            # Resolve relative to project root or this_year
            cand1 = Path.cwd() / data_yaml
            cand2 = run_dir.parent.parent / data_yaml
            data_yaml = cand1 if cand1.exists() else cand2

    plot_training_curves(run_dir / "results.csv", out_dir / "training_curves.png")
    plot_per_class_ap(run_dir / "metrics_test.json", out_dir / "per_class_ap.png")

    device = torch.device("cpu" if str(a.device) == "cpu" else f"cuda:{a.device}")
    evaluate_iou_and_render_rgb(run_dir, data_yaml, out_dir, device, conf_vis=a.conf, n_vis=a.n_vis)
    print("All plots and best-model RGB predictions saved to:", out_dir)


if __name__ == "__main__":
    main()
