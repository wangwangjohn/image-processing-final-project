"""
e2e_check.py - Sanity checks from e2e-plan.tex Sec. 9, step 4 (run from this_year/, CPU is fine):
  1. gradient reaches IID_model (param.grad not None / non-zero) from L_det + L_intrinsic
  2. NEM gets no gradient and its weights do not change
  3. RGB+S mode with the new channel weight = 0 gives the same YOLO output as plain RGB
  4. prints the magnitude of each loss term (to tune beta / lambda before training)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from e2e_loss import intrinsic_loss
from e2e_model import E2EModel

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "sun2d_yolo_noempty"


def load_batch(n: int = 2, size: int = 640):
    """n real train images, resized (stretched) to size x size, with YOLO-format labels."""
    files = sorted((DATA / "images" / "train").glob("*.jpg"))[:n]
    imgs, bi, cls, bb = [], [], [], []
    for i, f in enumerate(files):
        imgs.append(torch.from_numpy(np.asarray(Image.open(f).convert("RGB").resize((size, size)))).permute(2, 0, 1).float() / 255)
        lab = DATA / "labels" / "train" / (f.stem + ".txt")
        arr = np.loadtxt(lab, ndmin=2) if lab.exists() and lab.stat().st_size else np.zeros((0, 5))
        for c, x, y, w, h in arr:
            bi.append(i); cls.append(c); bb.append([x, y, w, h])
    batch = {
        "batch_idx": torch.tensor(bi, dtype=torch.float32),
        "cls": torch.tensor(cls, dtype=torch.float32).view(-1, 1),
        "bboxes": torch.tensor(bb, dtype=torch.float32).view(-1, 4),
    }
    return torch.stack(imgs), batch


def main():
    torch.manual_seed(0)
    imgs, batch = load_batch()
    print("batch:", tuple(imgs.shape), "boxes:", len(batch["cls"]))

    # ---- 1/2/4: gradients and loss magnitudes (mode R) ----
    m = E2EModel(mode="R")
    m.train()
    nem_before = [p.detach().clone() for p in m.niid.NEM_refine_model.parameters()]
    preds, d = m(imgs)
    l_det, items = m.detection_loss(preds, batch)
    l_int, parts = intrinsic_loss(d["x"], d["R_lin"], d["S"])
    total = l_det.sum() + l_int
    total.backward()
    print(f"L_det(sum)={l_det.sum().item():.3f}  items={ {k: round(float(v.sum()), 3) for k, v in items.items()} if isinstance(items, dict) else items.tolist() }")
    print(f"L_intrinsic={l_int.item():.4f}  parts={ {k: round(v.item(), 4) for k, v in parts.items()} }")

    iid_grads = [p.grad for p in m.iid_parameters()]
    n_none = sum(g is None for g in iid_grads)
    n_nonzero = sum(g is not None and g.abs().sum() > 0 for g in iid_grads)
    print(f"[1] IID_model params: {len(iid_grads)}, grad None: {n_none}, grad non-zero: {n_nonzero}")
    assert n_none == 0 and n_nonzero > 0, "no gradient reached IID_model"

    nem_params = [p for mod in m.nem_modules for p in mod.parameters()]
    assert all(p.grad is None for p in nem_params), "NEM received a gradient"
    assert all(torch.equal(a, b) for a, b in zip(nem_before, m.niid.NEM_refine_model.parameters())), "NEM weights changed"
    print(f"[2] NEM: {len(nem_params)} params, no grad, unchanged")

    # det-loss-only gradient must also reach IID_model (this is what makes it end-to-end)
    m.zero_grad()
    preds, d = m(imgs)
    m.detection_loss(preds, batch)[0].sum().backward()
    g = sum(float(p.grad.abs().sum()) for p in m.iid_parameters() if p.grad is not None)
    print(f"    L_det alone -> IID_model grad |sum| = {g:.3e}")
    assert g > 0, "L_det gradient does not reach IID_model"

    # ---- 3: RGB+S with zero-initialised 4th channel == plain RGB through the same YOLO ----
    m4 = E2EModel(mode="RGB+S")
    m4.eval()
    from ultralytics import YOLO
    ref = YOLO(str(ROOT / "last_year" / "yolov8n.pt")).model.eval()
    with torch.no_grad():
        d4 = m4.decompose(imgs)
        x4 = m4.bridge(imgs, d4)
        out4 = m4.yolo(x4)
        out_ref = ref(x4[:, :3])
    a = out4[0] if isinstance(out4, (tuple, list)) else out4
    b = out_ref[0] if isinstance(out_ref, (tuple, list)) else out_ref
    diff = (a - b).abs().max().item()
    print(f"[3] RGB+S (4th-channel weight 0) vs pretrained RGB YOLO: max |diff| = {diff:.2e}")
    assert diff < 1e-4, "RGB+S is not equivalent to RGB at initialisation"
    print("all checks passed")


if __name__ == "__main__":
    main()
