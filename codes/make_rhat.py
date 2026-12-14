"""
make_rhat.py - Build the reflectance dataset R_hat from the YOLO RGB dataset with NIID-Net (inference only).

For every image in <rgb_root>/images/{train,val,test}:
  1. run the pretrained NIID-Net (third_party/NIID-Net, default input size)
  2. take the reflectance output R, convert it to sRGB for display
  3. resize it back to the original image size (so YOLO boxes stay aligned)
  4. save it with the SAME file name under <rhat_root>/images/<split>
Labels are copied unchanged and data.yaml is rewritten (same classes / splits).
Already converted images are skipped, so the script can be stopped and resumed.

Usage (from the codes/ folder):
  python make_rhat.py
  python make_rhat.py --limit 5            # quick test on 5 images per split
  python make_rhat.py --splits val test    # only some splits
  python make_rhat.py --device 0           # use a GPU if available
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.transforms import functional as TF

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NIID_DIR = ROOT / "third_party" / "NIID-Net"


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate R_hat dataset with NIID-Net.")
    p.add_argument("--rgb_root", default=str(ROOT / "dataset" / "sun2d_yolo_noempty"))
    p.add_argument("--rhat_root", default=str(ROOT / "dataset" / "sun2d_yolo_noempty_Rhat"))
    p.add_argument("--weights", default=str(NIID_DIR / "pretrained_model" / "final.pth.tar"))
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    p.add_argument("--device", default="cpu", help="'cpu' or a GPU index such as 0")
    p.add_argument("--limit", type=int, default=0, help="only convert the first N images of each split (0 = all)")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    return p


def main() -> None:
    args = build_argparser().parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    # NIID-Net code uses relative imports from its own folder
    # resolve user paths BEFORE changing directory (NIID-Net needs its own folder as cwd)
    args.rgb_root = str(Path(args.rgb_root).resolve())
    args.rhat_root = str(Path(args.rhat_root).resolve())
    args.weights = str(Path(args.weights).resolve())
    sys.path.insert(0, str(NIID_DIR))
    os.chdir(NIID_DIR)
    # NIID-Net imports visdom only for training visualisation; inference does not need it.
    try:
        import visdom  # noqa: F401
    except ImportError:
        import types
        stub = types.ModuleType("visdom")
        stub.Visdom = object
        sys.modules["visdom"] = stub
    from config import TestOptions  # noqa: E402
    from models.manager import create_model  # noqa: E402
    from utils import pytorch_settings  # noqa: E402
    from utils.image_util import adjust_image_for_display  # noqa: E402

    gpu = None if str(args.device).lower() == "cpu" else [int(args.device)]
    opt = TestOptions()
    opt.parse({"pretrained_file": args.weights, "offline": True, "gpu_devices": gpu})
    pytorch_settings.set_(with_random=False, determine=True)
    model = create_model(opt)
    model.switch_to_eval()

    rgb_root, rhat_root = Path(args.rgb_root), Path(args.rhat_root)
    for split in args.splits:
        (rhat_root / "images" / split).mkdir(parents=True, exist_ok=True)
        lab_dst = rhat_root / "labels" / split
        if not lab_dst.exists():
            shutil.copytree(rgb_root / "labels" / split, lab_dst)

    data = yaml.safe_load((rgb_root / "data.yaml").read_text(encoding="utf-8"))
    data["path"] = str(rhat_root.resolve()).replace("\\", "/")
    (rhat_root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    t0 = time.time()
    done = 0
    for split in args.splits:
        files = sorted((rgb_root / "images" / split).glob("*.jpg"))
        if args.limit > 0:
            files = files[: args.limit]
        for k, f in enumerate(files):
            out_path = rhat_root / "images" / split / f.name
            if out_path.exists():
                continue
            img = Image.open(f).convert("RGB")
            W, H = img.size
            x = TF.to_tensor(img).to(torch.float32).unsqueeze(0)
            _, R, _, _, _ = model.predict({"input_srgb": x}, normal=False, IID=True, resize_input=True)
            r = adjust_image_for_display(R[0].cpu(), rescale=True, trans2srgb=True)
            r = torch.nn.functional.interpolate(r.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=True)[0]
            arr = (r.clamp(0, 1).numpy().transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
            Image.fromarray(arr, mode="RGB").save(out_path, quality=95)
            done += 1
            if done % 20 == 0 or k == len(files) - 1:
                el = time.time() - t0
                print(f"[{split}] {k + 1}/{len(files)}  converted={done}  {el / done:.2f}s/img", flush=True)

    print("done. R_hat dataset:", rhat_root / "data.yaml")


if __name__ == "__main__":
    main()
