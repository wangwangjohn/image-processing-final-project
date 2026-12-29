"""
train_e2e.py - End-to-end training of [frozen NEM] -> [IID_model, random init] -> YOLOv8n  (e2e-plan.tex, Sec. 4, 9-step 5).

Loss  = L_det + beta * L_intrinsic      (A-1 ablation: --no_intrinsic)
Schedule: first --warmup_epochs epochs YOLO is frozen (BN in eval) but L_det still back-propagates into IID_model;
          afterwards YOLO is released with its own learning rate (--lr_yolo).  --warmup_epochs 0 = A-2 ablation.
Validation: our own loop around Ultralytics' NMS and ap_per_class (the Ultralytics trainer cannot host a pre-network).

Experiments (see plan Sec. 6), run from this_year/:
  RGB   python train_e2e.py --mode RGB   --name rgb_base   (baseline: same pipeline, plain RGB, no NIID-Net; compare E5-* with this)
  E5-a  python train_e2e.py --mode R     --name e5a
  E5-b  python train_e2e.py --mode RGB+S --name e5b
  E5-b2 python train_e2e.py --mode RGB+S --s_init 1.0 --name e5b_s1   (S channel starts with a non-zero weight)
  A-1   python train_e2e.py --mode R --no_intrinsic --name a1
  A-2   python train_e2e.py --mode R --warmup_epochs 0 --name a2
Quick smoke test on CPU:
  python train_e2e.py --fraction 0.002 --val_fraction 0.01 --epochs 2 --warmup_epochs 1 --batch 4 --name smoke
(A-3, fine-tuning the OFFICIAL IID_model with distillation, is not implemented here.)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from e2e_loss import intrinsic_loss
from e2e_model import E2EModel, MODES

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "dataset" / "sun2d_yolo_noempty" / "data.yaml"


# ----------------------------------------------------------------------------- data
class YoloDirDataset(Dataset):
    """Images stretched to imgsz x imgsz (normalised YOLO boxes stay valid); horizontal flip as the only augmentation."""

    def __init__(self, root: Path, split: str, imgsz: int, train: bool, fraction: float = 1.0, seed: int = 42):
        files = sorted((root / "images" / split).glob("*.jpg"))
        if fraction < 1.0:
            rng = random.Random(seed)
            files = sorted(rng.sample(files, max(1, int(len(files) * fraction))))
        self.files, self.lab_dir, self.imgsz, self.train = files, root / "labels" / split, imgsz, train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        img = np.asarray(Image.open(f).convert("RGB").resize((self.imgsz, self.imgsz), Image.BILINEAR))
        lab = self.lab_dir / (f.stem + ".txt")
        t = np.loadtxt(lab, ndmin=2).astype(np.float32) if lab.exists() and lab.stat().st_size else np.zeros((0, 5), np.float32)
        if self.train and random.random() < 0.5:
            img = img[:, ::-1]
            t = t.copy()
            t[:, 1] = 1.0 - t[:, 1]
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return x, torch.from_numpy(t)


def collate(items):
    imgs = torch.stack([x for x, _ in items])
    bi, cls, bb = [], [], []
    for i, (_, t) in enumerate(items):
        if len(t):
            bi.append(torch.full((len(t),), float(i)))
            cls.append(t[:, 0:1])
            bb.append(t[:, 1:5])
    batch = {
        "batch_idx": torch.cat(bi) if bi else torch.zeros(0),
        "cls": torch.cat(cls) if cls else torch.zeros(0, 1),
        "bboxes": torch.cat(bb) if bb else torch.zeros(0, 4),
    }
    return imgs, batch


# ----------------------------------------------------------------------------- evaluation
def xywh2xyxy(b: torch.Tensor) -> torch.Tensor:
    return torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)


@torch.no_grad()
def evaluate(model: E2EModel, loader: DataLoader, device, nc: int, names: dict, conf=0.001, iou=0.7):
    """mAP@.5, mAP@.5:.95, precision, recall (+ per-class AP) with Ultralytics' NMS and ap_per_class."""
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.metrics import ap_per_class, box_iou

    model.eval()
    S = model.yolo_size
    iouv = torch.linspace(0.5, 0.95, 10)
    stats_tp, stats_conf, stats_pcls, tcls_all = [], [], [], []
    for imgs, batch in loader:
        imgs = imgs.to(device)
        out, _ = model(imgs)
        dets = non_max_suppression(out[0], conf, iou, max_det=300)
        for i, det in enumerate(dets):
            m = batch["batch_idx"] == i
            gcls = batch["cls"][m].view(-1)
            gbox = xywh2xyxy(batch["bboxes"][m]) * S
            tcls_all.append(gcls)
            det = det.cpu()
            tp = torch.zeros(len(det), 10, dtype=torch.bool)
            if len(det) and len(gbox):
                ious = box_iou(gbox, det[:, :4]) * (gcls[:, None] == det[:, 5][None])
                for k, th in enumerate(iouv):  # greedy one-to-one matching at each IoU threshold
                    g, d = torch.where(ious >= th)
                    if len(g):
                        mt = torch.stack([g, d, ious[g, d]], 1).numpy()
                        mt = mt[mt[:, 2].argsort()[::-1]]
                        mt = mt[np.unique(mt[:, 1], return_index=True)[1]]
                        mt = mt[np.unique(mt[:, 0], return_index=True)[1]]
                        tp[mt[:, 1].astype(int), k] = True
            stats_tp.append(tp)
            stats_conf.append(det[:, 4])
            stats_pcls.append(det[:, 5])
    tp = torch.cat(stats_tp).numpy()
    cf, pc, tc = torch.cat(stats_conf).numpy(), torch.cat(stats_pcls).numpy(), torch.cat(tcls_all).numpy()
    res = {"mAP50": 0.0, "mAP50-95": 0.0, "precision": 0.0, "recall": 0.0, "per_class_AP50-95": {}}
    if len(tp) == 0 or len(tc) == 0:
        return res
    r = ap_per_class(tp, cf, pc, tc)
    p_, r_, ap, ap_cls = r[2], r[3], r[5], r[6]
    res.update(mAP50=float(ap[:, 0].mean()), **{"mAP50-95": float(ap.mean())},
               precision=float(p_.mean()), recall=float(r_.mean()))
    res["per_class_AP50-95"] = {names.get(int(c), str(int(c))): float(ap[j].mean()) for j, c in enumerate(ap_cls)}
    return res


# ----------------------------------------------------------------------------- main
def build_argparser():
    p = argparse.ArgumentParser(description="End-to-end NIID-Net(IID) + YOLOv8n training.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--mode", choices=MODES, default="R")
    p.add_argument("--name", default="e2e")
    p.add_argument("--project", default=str(ROOT / "this_year" / "runs"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--warmup_epochs", type=int, default=5, help="k: epochs with YOLO frozen (0 = A-2 ablation)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--lr_iid", type=float, default=1e-4)
    p.add_argument("--lr_yolo", type=float, default=1e-4, help="YOLO lr after warm-up (plan: raise to 1e-3 once stable)")
    p.add_argument("--beta", type=float, default=1.0, help="outer weight of L_intrinsic")
    p.add_argument("--lambda_r", type=float, default=0.1)
    p.add_argument("--lambda_s", type=float, default=0.1)
    p.add_argument("--s_init", type=float, default=0.0,
                   help="RGB+S only: initial S-channel weight = s_init * mean RGB weight of the first conv (0 = original)")
    p.add_argument("--no_intrinsic", action="store_true", help="A-1: train with L_det only")
    p.add_argument("--fraction", type=float, default=1.0, help="fraction of train images (smoke tests)")
    p.add_argument("--val_fraction", type=float, default=1.0)
    p.add_argument("--val_every", type=int, default=1)
    p.add_argument("--device", default="cpu", help="'cpu' or a GPU index")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--grad_clip", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", help="use CUDA FP16 automatic mixed precision (saves ~45% VRAM)")
    p.add_argument("--no_test", action="store_true", help="skip the final test-split evaluation")
    return p


def main():
    args = build_argparser().parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cpu" if str(args.device) == "cpu" else f"cuda:{args.device}")

    data = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    root = Path(data.get("path", Path(args.data).parent))
    if not root.is_absolute():
        root = Path(args.data).parent / root
    names = data["names"] if isinstance(data["names"], dict) else dict(enumerate(data["names"]))
    nc = int(data["nc"]) if "nc" in data else len(names)

    train_ds = YoloDirDataset(root, "train", args.imgsz, True, args.fraction, args.seed)
    val_ds = YoloDirDataset(root, "val", args.imgsz, False, args.val_fraction, args.seed)
    kw = dict(batch_size=args.batch, collate_fn=collate, num_workers=args.workers, pin_memory=device.type == "cuda")
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > args.batch, **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)
    print(f"train {len(train_ds)} imgs | val {len(val_ds)} imgs | mode={args.mode} | device={device}")

    if args.mode == "RGB" and args.warmup_epochs != 0:
        print("mode RGB has nothing but YOLO to train -> forcing --warmup_epochs 0")
        args.warmup_epochs = 0
    model = E2EModel(mode=args.mode, yolo_size=args.imgsz, s_init=args.s_init).to(device)
    # COCO head has 80 classes; replace it with an nc-class head while keeping the pretrained backbone/neck
    if model.yolo.nc != nc:
        model.yolo = _reset_head(model.yolo, nc, names)
        model._criterion = None
    opt = torch.optim.AdamW(
        [{"params": list(model.iid_parameters()), "lr": args.lr_iid, "weight_decay": 0.0},
         {"params": list(model.yolo_parameters()), "lr": args.lr_yolo, "weight_decay": 5e-4}])

    out_dir = Path(args.project) / args.name
    (out_dir / "weights").mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    csv_path = out_dir / "results.csv"
    cols = ["epoch", "yolo_frozen", "L_det", "L_intrinsic", "data", "reg_R", "reg_S",
            "mAP50", "mAP50-95", "precision", "recall", "time_s", "S_weight_ratio"]
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow(cols)

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, t0 = -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.warmup_epochs
        model.set_yolo_frozen(frozen)
        model.train()
        opt.param_groups[1]["lr"] = args.lr_yolo
        acc = {"det": 0.0, "int": 0.0, "data": 0.0, "reg_R": 0.0, "reg_S": 0.0}
        n = 0
        for it, (imgs, batch) in enumerate(train_dl):
            imgs = imgs.to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds, d = model(imgs)
                l_det, _ = model.detection_loss(preds, batch)
                l_det = l_det.sum() / imgs.shape[0]  # per-image mean (Ultralytics returns batch-scaled loss)
            if args.mode == "RGB":  # no decomposition -> no intrinsic loss
                l_int, parts = l_det.new_zeros(()), {k: l_det.new_zeros(()) for k in ("data", "reg_R", "reg_S")}
            else:
                # Keep log-domain intrinsic loss in FP32 for numerical stability
                l_int, parts = intrinsic_loss(
                    d["x"].float(), d["R_lin"].float(), d["S"].float(), args.lambda_r, args.lambda_s
                )
            loss = l_det.float() if (args.no_intrinsic or args.mode == "RGB") else l_det.float() + args.beta * l_int
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], args.grad_clip)
            scaler.step(opt)
            scaler.update()
            acc["det"] += float(l_det.detach()); acc["int"] += float(l_int.detach()); n += 1
            for k in ("data", "reg_R", "reg_S"):
                acc[k] += float(parts[k])
            if it % 50 == 0:
                print(f"ep {epoch}/{args.epochs} it {it}/{len(train_dl)} L_det {float(l_det):.3f} "
                      f"L_int {float(l_int):.3f} {'[YOLO frozen]' if frozen else ''}", flush=True)
        m = {k: v / max(n, 1) for k, v in acc.items()}
        res = {"mAP50": float("nan"), "mAP50-95": float("nan"), "precision": float("nan"), "recall": float("nan")}
        if epoch % args.val_every == 0 or epoch == args.epochs:
            res = evaluate(model, val_dl, device, nc, names)
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, int(frozen), f"{m['det']:.4f}", f"{m['int']:.4f}", f"{m['data']:.4f}",
                                    f"{m['reg_R']:.4f}", f"{m['reg_S']:.4f}", f"{res['mAP50']:.4f}",
                                    f"{res['mAP50-95']:.4f}", f"{res['precision']:.4f}", f"{res['recall']:.4f}",
                                    f"{time.time() - t0:.0f}", f"{s_weight_ratio(model):.4f}"])
        print(f"== epoch {epoch}: L_det {m['det']:.3f} L_int {m['int']:.3f} | val mAP50 {res['mAP50']:.4f} "
              f"mAP50-95 {res['mAP50-95']:.4f} | S/RGB weight {s_weight_ratio(model):.4f}", flush=True)
        ckpt = {"state_dict": model.state_dict(), "mode": args.mode, "nc": nc, "names": names, "epoch": epoch,
                "args": vars(args)}
        torch.save(ckpt, out_dir / "weights" / "last.pt")
        if res["mAP50-95"] == res["mAP50-95"] and res["mAP50-95"] > best:  # not NaN
            best = res["mAP50-95"]
            torch.save(ckpt, out_dir / "weights" / "best.pt")

    # final: test split with the best weights
    if not args.no_test and (out_dir / "weights" / "best.pt").exists():
        model.load_state_dict(torch.load(out_dir / "weights" / "best.pt", map_location=device, weights_only=False)["state_dict"])
        test_ds = YoloDirDataset(root, "test", args.imgsz, False, args.val_fraction, args.seed)
        test_dl = DataLoader(test_ds, shuffle=False, **kw)
        res = evaluate(model, test_dl, device, nc, names)
        (out_dir / "metrics_test.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("TEST:", json.dumps({k: v for k, v in res.items() if k != "per_class_AP50-95"}))
    print("done ->", out_dir)


def s_weight_ratio(model: E2EModel) -> float:
    """L2 norm of the S-channel weights / mean L2 norm of the R, G, B channel weights in YOLO's first conv (0 if no S)."""
    w = model.yolo.model[0].conv.weight.detach()
    if w.shape[1] < 4:
        return 0.0
    n = w.pow(2).sum(dim=(0, 2, 3)).sqrt()
    return float(n[3] / n[:3].mean())


def _reset_head(det_model, nc: int, names: dict):
    """Swap only the last 1x1 class conv of each Detect branch for an `nc`-class one; every other pretrained weight is kept."""
    import torch.nn as nn
    head = det_model.model[-1]
    for branch in head.cv3:
        old = branch[-1]
        assert isinstance(old, nn.Conv2d), f"unexpected cls branch layer: {type(old)}"
        branch[-1] = nn.Conv2d(old.in_channels, nc, 1).to(device=old.weight.device, dtype=old.weight.dtype)
    head.nc = nc
    head.no = nc + head.reg_max * 4
    head.bias_init()
    det_model.nc = nc
    det_model.names = {int(k): v for k, v in names.items()}
    return det_model


if __name__ == "__main__":
    main()
