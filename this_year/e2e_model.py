"""
e2e_model.py - End-to-end model: [frozen NEM] -> [trainable, randomly initialised IID_model] -> differentiable bridge -> YOLOv8n
(see e2e-plan.tex, Sec. 2 and 5).

  RGB image I (0..1)
    -> resize to nem_size, ImageNet normalisation
    -> NEM (official pretrained weights, FROZEN, run under no_grad)  -> normals N, features x_b1..b3
    -> IID_model (RANDOM init, trained)                              -> log R, L
    -> R = exp(log R) (linear RGB),  S = relu(N . L)
    -> bridge (differentiable): pick YOLO input by `mode`, resize to YOLO size
    -> YOLOv8n (COCO pretrained)

Modes:  "RGB"    baseline: YOLO sees the plain RGB image; no NEM / IID_model at all (same data pipeline and loss otherwise)
        "R"      YOLO sees R_hat (3 ch)
        "RGB+S"  YOLO sees [RGB, S_hat] (4 ch); first conv gets a 4th input channel initialised to s_init * mean RGB weight (default 0)

Usage (from this_year/):  python e2e_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from e2e_loss import linear_to_srgb, srgb_to_linear

ROOT = Path(__file__).resolve().parent.parent
NIID_DIR = ROOT / "third_party" / "NIID-Net"
DEFAULT_NIID_WEIGHTS = NIID_DIR / "pretrained_model" / "final.pth.tar"

MODES = ("RGB", "R", "RGB+S")


def _import_niid():
    """Import NIID-Net's NIIDNet class without changing the working directory."""
    if str(NIID_DIR) not in sys.path:
        sys.path.insert(0, str(NIID_DIR))
    from models.niid_net import NIIDNet  # noqa: E402
    return NIIDNet


def expand_first_conv(yolo_model: nn.Module, in_ch: int = 4, s_init: float = 0.0) -> None:
    """Make the first Conv of a DetectionModel accept `in_ch` channels. New channels start at
    s_init * (mean of the pretrained RGB weights); s_init=0 behaves exactly like the pretrained RGB model."""
    first = yolo_model.model[0].conv
    if first.in_channels == in_ch:
        return
    new = nn.Conv2d(in_ch, first.out_channels, first.kernel_size, first.stride, first.padding,
                    dilation=first.dilation, groups=first.groups, bias=first.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, : first.in_channels] = first.weight
        new.weight[:, first.in_channels :] = s_init * first.weight.mean(dim=1, keepdim=True)
        if first.bias is not None:
            new.bias.copy_(first.bias)
    yolo_model.model[0].conv = new


class E2EModel(nn.Module):
    def __init__(
        self,
        mode: str = "R",
        yolo_weights: str = str(ROOT / "last_year" / "yolov8n.pt"),
        niid_weights: str | Path = DEFAULT_NIID_WEIGHTS,
        nem_size: Tuple[int, int] = (320, 320),
        yolo_size: int = 640,
        s_init: float = 0.0,
    ):
        super().__init__()
        assert mode in MODES, f"mode must be one of {MODES}"
        self.mode = mode
        self.nem_size = tuple(nem_size)
        self.yolo_size = yolo_size

        # --- NIID-Net: only NEM is loaded from the official checkpoint; IID_model stays randomly initialised ---
        # (the plain-RGB baseline does not use NIID-Net at all)
        self.niid = None
        if mode != "RGB":
            niid = _import_niid()()
            ckpt = torch.load(str(niid_weights), map_location="cpu", weights_only=False)
            niid.NEM_coarse_model.load_state_dict(ckpt["NEM_coarse_state_dict"])
            niid.NEM_refine_model.load_state_dict(ckpt["NEM_refine_state_dict"])
            self.niid = niid
            for p in list(niid.NEM_coarse_model.parameters()) + list(niid.NEM_refine_model.parameters()):
                p.requires_grad = False
            self.niid.stats_mean.requires_grad = False
            self.niid.stats_std.requires_grad = False

        # --- YOLOv8n (Ultralytics) ---
        from ultralytics import YOLO
        from ultralytics.cfg import get_cfg
        from ultralytics.utils import DEFAULT_CFG

        self.yolo = YOLO(yolo_weights).model
        if mode == "RGB+S":
            expand_first_conv(self.yolo, 4, s_init)
        self.yolo.args = get_cfg(DEFAULT_CFG)  # loss hyper-parameters (box / cls / dfl gains)
        self._criterion = None

    # ----- parameter groups / freezing -----
    @property
    def nem_modules(self):
        return [] if self.niid is None else [self.niid.NEM_coarse_model, self.niid.NEM_refine_model]

    def iid_parameters(self):
        return iter(()) if self.niid is None else self.niid.IID_model.parameters()

    def yolo_parameters(self):
        return self.yolo.parameters()

    def set_yolo_frozen(self, frozen: bool) -> None:
        """Warm-up: freeze YOLO weights and put its BatchNorm in eval mode (plan Sec. 4)."""
        for p in self.yolo.parameters():
            p.requires_grad = not frozen
        self._yolo_frozen = frozen

    def train(self, mode: bool = True):
        super().train(mode)
        for m in self.nem_modules:  # NEM is always eval (frozen BN statistics)
            m.eval()
        if mode and getattr(self, "_yolo_frozen", False):
            self.yolo.eval()
        return self

    # ----- decomposition -----
    def decompose(self, img_srgb: torch.Tensor) -> Dict[str, torch.Tensor]:
        """img_srgb: Bx3xHxW in [0,1].  Returns dict with R_lin (Bx3xhxw), S (Bx1xhxw), N, at nem_size."""
        x = F.interpolate(img_srgb, size=self.nem_size, mode="bilinear", align_corners=True)
        xn = (x - self.niid.stats_mean) / self.niid.stats_std
        with torch.no_grad():  # NEM sits upstream of IID_model: no gradient needed through it
            (xb1, xb2, xb3, xb4), dec = self.niid.NEM_coarse_model(xn)
            N = self.niid.NEM_refine_model(dec, xb1, xb2, xb3, xb4) * 2.0 - 1.0
            if N.shape[-2:] != x.shape[-2:]:
                N = F.interpolate(N, size=x.shape[-2:], mode="bilinear", align_corners=True)
            feats = (xb1, xb2, xb3)
        log_R, L = self.niid.IID_model(x, feats, True, True)
        R = torch.exp(log_R.clamp(max=5.0))
        S, _ = self.niid.render(N, L)
        return {"x": x, "R_lin": R, "S": S, "N": N}

    # ----- differentiable bridge -----
    def bridge(self, img_srgb: torch.Tensor, d: Dict[str, torch.Tensor]) -> torch.Tensor:
        sz = (self.yolo_size, self.yolo_size)
        if self.mode == "RGB":
            out = F.interpolate(img_srgb, size=sz, mode="bilinear", align_corners=True)
        elif self.mode == "R":
            R = d["R_lin"]
            # per-image mean normalisation fixes the c*R vs S/c scale ambiguity (no distillation anchor)
            tgt = srgb_to_linear(d["x"]).mean(dim=(1, 2, 3), keepdim=True)
            R = R / R.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6) * tgt
            out = linear_to_srgb(R)
            out = F.interpolate(out, size=sz, mode="bilinear", align_corners=True)
        else:
            S = d["S"]
            S = S / S.amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)  # scale to 0..1
            S = F.interpolate(S, size=sz, mode="bilinear", align_corners=True)
            rgb = F.interpolate(img_srgb, size=sz, mode="bilinear", align_corners=True)  # RGB+S
            out = torch.cat([rgb, S], dim=1)
        return out

    def forward(self, img_srgb: torch.Tensor):
        """Returns (yolo_preds, decomposition dict). In train mode yolo_preds is Ultralytics' raw training output."""
        d = {} if self.mode == "RGB" else self.decompose(img_srgb)
        x = self.bridge(img_srgb, d)
        return self.yolo(x), d

    def detection_loss(self, preds, batch: dict):
        """Ultralytics v8 detection loss (box + cls + dfl). batch needs batch_idx, cls, bboxes (normalised xywh)."""
        from ultralytics.utils.loss import v8DetectionLoss
        if self._criterion is None:
            self._criterion = v8DetectionLoss(self.yolo)
        return self._criterion(preds, batch)
