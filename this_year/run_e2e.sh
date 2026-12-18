#!/usr/bin/env bash
# End-to-end training runs on a GPU machine (e2e-plan.tex, Sec. 6).  Run from anywhere:  bash this_year/run_e2e.sh <step> ...
#
#   steps: check  smoke  pilot  rgb  e5a  e5b  a1  a2  all
#   bash run_e2e.sh check smoke pilot      # first time: sanity checks, 2-epoch run, 10% data run (E5-a)
#   bash run_e2e.sh rgb e5a e5b            # main comparison: plain RGB baseline vs R_hat vs RGB+S_hat (all same pipeline)
#   bash run_e2e.sh a1 a2                  # ablations
#
# Settings by environment variable, e.g.  DEVICE=1 BATCH=8 EPOCHS=30 bash run_e2e.sh e5a
#   DEVICE=0  EPOCHS=50  BATCH=16  WORKERS=4  WARMUP=5  LR_IID=1e-4  LR_YOLO=1e-4  BETA=1.0
#
# Needs (see README.md): dataset/sun2d_yolo_noempty/, third_party/NIID-Net/pretrained_model/final.pth.tar.
# Output: this_year/runs/<name>/{results.csv, weights/best.pt, metrics_test.json}.  Re-running a name overwrites it.
set -euo pipefail
cd "$(dirname "$0")"

DEVICE="${DEVICE:-0}"; EPOCHS="${EPOCHS:-50}"; BATCH="${BATCH:-16}"; WORKERS="${WORKERS:-4}"
WARMUP="${WARMUP:-5}"; LR_IID="${LR_IID:-1e-4}"; LR_YOLO="${LR_YOLO:-1e-4}"; BETA="${BETA:-1.0}"
COMMON=(--device "$DEVICE" --batch "$BATCH" --workers "$WORKERS" --lr_iid "$LR_IID" --lr_yolo "$LR_YOLO" --beta "$BETA")

step_check() { python e2e_check.py; python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('GPU:', torch.cuda.get_device_name(0))"; }
step_smoke() { python train_e2e.py "${COMMON[@]}" --fraction 0.002 --val_fraction 0.01 --epochs 2 --warmup_epochs 1 --batch 4 --name smoke; }
step_pilot() { python train_e2e.py "${COMMON[@]}" --mode R --fraction 0.1 --val_fraction 0.3 --epochs 10 --warmup_epochs 2 --name pilot_e5a; }
step_rgb()   { python train_e2e.py "${COMMON[@]}" --mode RGB   --epochs "$EPOCHS" --name rgb_base; }
step_e5a()   { python train_e2e.py "${COMMON[@]}" --mode R     --epochs "$EPOCHS" --warmup_epochs "$WARMUP" --name e5a; }
step_e5b()   { python train_e2e.py "${COMMON[@]}" --mode RGB+S --epochs "$EPOCHS" --warmup_epochs "$WARMUP" --name e5b; }
step_a1()    { python train_e2e.py "${COMMON[@]}" --mode R --no_intrinsic --epochs "$EPOCHS" --warmup_epochs "$WARMUP" --name a1; }
step_a2()    { python train_e2e.py "${COMMON[@]}" --mode R --epochs "$EPOCHS" --warmup_epochs 0 --name a2; }

STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && { echo "usage: bash run_e2e.sh check|smoke|pilot|rgb|e5a|e5b|a1|a2|all"; exit 1; }
[ "${STEPS[0]}" = all ] && STEPS=(check rgb e5a e5b a1 a2)
for s in "${STEPS[@]}"; do echo "=================== step: $s ==================="; "step_$s"; done
echo "finished. results are under this_year/runs/"
