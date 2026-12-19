"""
visualize_decomp.py - Look at, and indirectly check, the intrinsic decomposition learned by an end-to-end run.

SUN RGB-D has NO ground-truth reflectance / shading, so nothing here proves the decomposition is "correct".
It gives (a) pictures and (b) indirect evidence, side by side with the OFFICIAL NIID-Net (inference mode) as a reference:

  recon_err      mean | log I - log R - log S |   (I in linear RGB)                        lower = more self-consistent
  invariance     relative change of R when the input is darkened by c:  mean|R(cI)-R(I)| / mean|R(I)|
                 (a true reflectance does not change with the light level; the raw image changes by 1-c)  lower = better
  corr_R_I       Pearson corr. of luminance(R) and luminance(I)     close to 1  -> R is just a copy of the image (no de-shading)
  corr_S_I       Pearson corr. of S and luminance(I)
  std_logS       std of log S                                        close to 0  -> S is flat (decomposition collapsed)
  std_logR       std of log R                                        close to 0  -> R is flat; then `invariance` is trivially ~0, do NOT read it as success
  R_vs_official  corr. of log R(ours) and log R(official), after per-image mean normalisation   (observation only, not a target)

Per image it writes a panel:  input | R ours | S ours | R*S ours | R official | S official
and  metrics.csv / summary.json / overview.png  in --out.

Usage (from this_year/):
  python visualize_decomp.py --weights runs/e5a/weights/best.pt --split val --n 16 --out runs/e5a/decomp
  python visualize_decomp.py --weights runs/e5b/weights/best.pt --no_official        # skip the official-model column
Works for checkpoints of mode R, S and RGB+S (the baseline mode RGB has no decomposition).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from e2e_loss import EPS, linear_to_srgb, srgb_to_linear
from e2e_model import DEFAULT_NIID_WEIGHTS, E2EModel

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "dataset" / "sun2d_yolo_noempty" / "data.yaml"
LUM = torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)


def load_ours(weights: str, device) -> E2EModel:
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    if ck.get("mode") == "RGB":
        raise SystemExit("this checkpoint is the plain-RGB baseline: it has no decomposition to visualise")
    model = E2EModel(mode="R")  # YOLO part is not needed here; only NEM + IID_model are used
    iid = {k[len("niid.IID_model."):]: v for k, v in ck["state_dict"].items() if k.startswith("niid.IID_model.")}
    model.niid.IID_model.load_state_dict(iid)
    return model.to(device).eval()


def load_official(device) -> E2EModel:
    model = E2EModel(mode="R")
    ck = torch.load(str(DEFAULT_NIID_WEIGHTS), map_location="cpu", weights_only=False)
    model.niid.IID_model.load_state_dict(ck["IID_state_dict"])
    return model.to(device).eval()


def mean_norm(R: torch.Tensor, ref_lin: torch.Tensor) -> torch.Tensor:
    """Per-image mean normalisation, same as the bridge of mode R (so what we draw is what YOLO would see)."""
    return R / R.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6) * ref_lin.mean(dim=(1, 2, 3), keepdim=True)


def lum(x: torch.Tensor) -> torch.Tensor:
    return (x * LUM.to(x.device)).sum(1, keepdim=True)


def pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.flatten() - a.mean(), b.flatten() - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-12))


@torch.no_grad()
def analyse(model: E2EModel, img: torch.Tensor, darken=(0.5, 0.7)):
    d = model.decompose(img)
    I_lin = srgb_to_linear(d["x"])
    R, S = d["R_lin"], d["S"]
    m = {
        "recon_err": float((torch.log(I_lin.clamp(min=EPS)) - torch.log(R.clamp(min=EPS)) - torch.log(S.clamp(min=EPS))).abs().mean()),
        "corr_R_I": pearson(lum(mean_norm(R, I_lin)), lum(I_lin)),
        "corr_S_I": pearson(S, lum(I_lin)),
        "std_logS": float(torch.log(S.clamp(min=EPS)).std()),
        "std_logR": float(torch.log(R.clamp(min=EPS)).std()),
    }
    for c in darken:
        # darken in LINEAR light (a pure change of illumination level), then go back to sRGB for the network
        R2 = model.decompose(linear_to_srgb(I_lin * c).clamp(0, 1))["R_lin"]
        m[f"invariance_c{c}"] = float((R2 - R).abs().mean() / R.abs().mean().clamp(min=1e-6))
    return d, m


def to_u8(x: torch.Tensor) -> np.ndarray:
    return (x[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def render(d, ref_lin=None):
    I_lin = srgb_to_linear(d["x"])
    R_show = linear_to_srgb(mean_norm(d["R_lin"], I_lin))
    S = d["S"] / d["S"].amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
    recon = linear_to_srgb(d["R_lin"] * d["S"])
    return R_show, S.expand(-1, 3, -1, -1), recon


def label(arr: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(arr)
    ImageDraw.Draw(im).rectangle([0, 0, 8 * len(text) + 6, 14], fill=(0, 0, 0))
    ImageDraw.Draw(im).text((3, 1), text, fill=(255, 255, 255))
    return np.asarray(im)


def pick_images(data_yaml: Path, split: str, n: int):
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(data.get("path", data_yaml.parent))
    files = sorted((root / "images" / split).glob("*.jpg"))
    idx = np.linspace(0, len(files) - 1, min(n, len(files))).round().astype(int)  # evenly spaced, deterministic
    return [files[i] for i in sorted(set(idx))]


def main():
    ap = argparse.ArgumentParser(description="Visualise and indirectly check the learned decomposition.")
    ap.add_argument("--weights", required=True, help="best.pt / last.pt of a train_e2e.py run (mode R, S or RGB+S)")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640, help="images are stretched to this size first, as in training")
    ap.add_argument("--out", default=None, help="default: <run folder>/decomp")
    ap.add_argument("--no_official", action="store_true", help="skip the official NIID-Net reference")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    device = torch.device("cpu" if a.device == "cpu" else f"cuda:{a.device}")
    out = Path(a.out) if a.out else Path(a.weights).resolve().parent.parent / "decomp"
    (out / "panels").mkdir(parents=True, exist_ok=True)

    ours = load_ours(a.weights, device)
    off = None if a.no_official else load_official(device)

    rows, panels = [], []
    for f in pick_images(Path(a.data), a.split, a.n):
        im = np.asarray(Image.open(f).convert("RGB").resize((a.imgsz, a.imgsz), Image.BILINEAR))
        img = (torch.from_numpy(im.copy()).permute(2, 0, 1).float() / 255.0).unsqueeze(0).to(device)
        d, m = analyse(ours, img)
        cols = [("input", d["x"]), ("R ours", None), ("S ours", None), ("R*S ours", None)]
        Ro, So, Rc = render(d)
        tiles = [label(to_u8(d["x"]), "input"), label(to_u8(Ro), "R ours"), label(to_u8(So), "S ours"), label(to_u8(Rc), "R*S ours")]
        row = {"image": f.name, **{k: round(v, 4) for k, v in m.items()}}
        if off is not None:
            d2, m2 = analyse(off, img)
            row.update({f"off_{k}": round(v, 4) for k, v in m2.items()})
            I_lin = srgb_to_linear(d["x"])
            lo = torch.log(mean_norm(d["R_lin"], I_lin).clamp(min=EPS))
            lf = torch.log(mean_norm(d2["R_lin"], I_lin).clamp(min=EPS))
            row["R_vs_official"] = round(pearson(lo, lf), 4)
            Rf, Sf, _ = render(d2)
            tiles += [label(to_u8(Rf), "R official"), label(to_u8(Sf), "S official")]
        panel = np.concatenate(tiles, axis=1)
        Image.fromarray(panel).save(out / "panels" / (f.stem + ".png"))
        panels.append(panel)
        rows.append(row)

    with open(out / "metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    keys = [k for k in rows[0] if k != "image"]
    summary = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
    summary["n_images"] = len(rows)
    summary["raw_image_invariance_baseline"] = {"c0.5": 0.5, "c0.7": 0.3}  # |cI - I| / |I| = 1 - c
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Image.fromarray(np.concatenate(panels[:8], axis=0)).save(out / "overview.png")

    print(f"{len(rows)} images -> {out}")
    print(f"{'metric':<24}{'ours':>10}{'official':>10}")
    for k in keys:
        if k.startswith("off_") or k == "R_vs_official":
            continue
        print(f"{k:<24}{summary[k]:>10.4f}{summary.get('off_' + k, float('nan')):>10.4f}")
    if "R_vs_official" in summary:
        print(f"{'R_vs_official':<24}{summary['R_vs_official']:>10.4f}")
    print("raw-image invariance baseline: c=0.5 -> 0.5, c=0.7 -> 0.3 (an R that ignores lighting should be well below these)")


if __name__ == "__main__":
    main()
