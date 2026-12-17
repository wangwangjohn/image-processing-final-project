#!/usr/bin/env bash
# Full-scale reproduction of the previous-year project (same settings as the report).
#
#   bash run_all.sh                 # run every step
#   bash run_all.sh data rhat       # run only some steps
#   steps: data  rhat  train_e1  train_e3  eval  ablation
#
# Environment variables (defaults = previous-year settings):
#   DEVICE=0  EPOCHS=100  IMGSZ=640  BATCH=16  WORKERS=8
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/codes"

DEVICE="${DEVICE:-0}"
EPOCHS="${EPOCHS:-100}"
IMGSZ="${IMGSZ:-640}"
BATCH="${BATCH:-16}"
WORKERS="${WORKERS:-8}"

RGB_DATA="$ROOT/dataset/sun2d_yolo_noempty/data.yaml"
RHAT_DATA="$ROOT/dataset/sun2d_yolo_noempty_Rhat/data.yaml"
RUNS="$ROOT/codes/runs"            # absolute path -> weights land in runs/<name>/weights/best.pt

step_data()     { python3 prepare_data.py; }
step_rhat()     { python3 make_rhat.py --device "$DEVICE"; }      # resumable: skips finished images
step_train_e1() { python3 train.py --data "$RGB_DATA"  --name yolov8n_rgb  --project "$RUNS" \
                    --epochs "$EPOCHS" --imgsz "$IMGSZ" --batch "$BATCH" --workers "$WORKERS" --device "$DEVICE"; }
step_train_e3() { python3 train.py --data "$RHAT_DATA" --name yolov8n_rhat --project "$RUNS" \
                    --epochs "$EPOCHS" --imgsz "$IMGSZ" --batch "$BATCH" --workers "$WORKERS" --device "$DEVICE"; }
step_eval() {
  python3 eval.py --weights "$RUNS/yolov8n_rgb/weights/best.pt"  --data "$RGB_DATA"  --name rgb  \
                 --project "$RUNS/eval" --imgsz "$IMGSZ" --device "$DEVICE" --workers 0
  python3 eval.py --weights "$RUNS/yolov8n_rhat/weights/best.pt" --data "$RHAT_DATA" --name rhat \
                 --project "$RUNS/eval" --imgsz "$IMGSZ" --device "$DEVICE" --workers 0
}
step_ablation() { python3 ablation_study.py --device "$DEVICE" --splits val test; }

STEPS=("$@")
if [ ${#STEPS[@]} -eq 0 ]; then STEPS=(data rhat train_e1 train_e3 eval ablation); fi
for s in "${STEPS[@]}"; do
  echo "=================== step: $s ==================="
  "step_$s"
done
echo "all requested steps finished. results are under codes/runs/"
