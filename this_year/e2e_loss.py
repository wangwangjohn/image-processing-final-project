"""
e2e_loss.py - Self-supervised intrinsic-decomposition loss for end-to-end training (see e2e-plan.tex, Sec. 3).

    L_intrinsic = || log I - log R - log S ||_1
                  + lambda_R * || grad log R ||_1      (R piecewise constant, keeps sharp material edges)
                  + lambda_S * || grad log S ||_2^2    (S smooth)

I is converted to LINEAR RGB first (NIID-Net's R is linear RGB). log() is always preceded by clamp(min=1e-4).
No ground-truth R/S and no distillation term is used.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-4


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp(min=1e-8) ** (1 / 2.4) - 0.055)


def _grad_xy(x: torch.Tensor):
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


def intrinsic_loss(
    img_srgb: torch.Tensor,
    R_lin: torch.Tensor,
    S: torch.Tensor,
    lambda_r: float = 0.1,
    lambda_s: float = 0.1,
):
    """img_srgb: Bx3xHxW in [0,1]; R_lin: Bx3xHxW linear reflectance; S: Bx1xHxW shading intensity.
    Returns (total, dict of the terms) so each term can be logged separately."""
    I_lin = srgb_to_linear(img_srgb)
    logI = torch.log(I_lin.clamp(min=EPS))
    logR = torch.log(R_lin.clamp(min=EPS))
    logS = torch.log(S.clamp(min=EPS))

    data = (logI - logR - logS).abs().mean()

    rx, ry = _grad_xy(logR)
    reg_r = rx.abs().mean() + ry.abs().mean()

    sx, sy = _grad_xy(logS)
    reg_s = (sx ** 2).mean() + (sy ** 2).mean()

    total = data + lambda_r * reg_r + lambda_s * reg_s
    parts = {"data": data.detach(), "reg_R": reg_r.detach(), "reg_S": reg_s.detach()}
    return total, parts
