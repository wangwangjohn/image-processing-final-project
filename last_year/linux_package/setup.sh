#!/usr/bin/env bash
# One-time setup: python3 deps, NIID-Net source and its pretrained weights.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "[1/3] python3 packages"
pip install -r requirements.txt

echo "[2/3] NIID-Net source (official repo, inference only)"
mkdir -p third_party
if [ ! -d third_party/NIID-Net ]; then
  git clone --depth 1 https://github.com/zju3dv/NIID-Net third_party/NIID-Net
fi

echo "[3/3] NIID-Net pretrained weights (~1 GB, from the official README link)"
mkdir -p third_party/NIID-Net/pretrained_model
if [ ! -f third_party/NIID-Net/pretrained_model/final.pth.tar ]; then
  python3 -m gdown "https://drive.google.com/uc?id=160NzDEmC8okb6vgTNTyzmhaYa-Lqo-Ft" \
      -O third_party/NIID-Net/pretrained_model/final.pth.tar
fi

if [ ! -f archive/MYSUN/info.json ] || [ ! -d archive/MYSUN/image ]; then
  echo
  echo "!! dataset missing: put info.json and the image/ folder into archive/MYSUN/"
  echo "   (depth/ and depth_bfx/ are NOT needed)"
fi
python3 -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
echo "setup done."
