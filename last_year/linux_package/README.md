# Reproduce the previous-year project on Linux (full scale)

Compares E1 (train RGB, test RGB) with E3 (train R_hat, test R_hat), where R_hat is the reflectance image
from a pretrained NIID-Net. Detector: YOLOv8n. Defaults follow the previous-year report
(640 px, 100 epochs, batch 16, Adam, lr 1e-3, patience 20, seed 42, top-12 SUN RGB-D classes, 80/10/10 split).

## Layout
```
linux_package/
  setup.sh  run_all.sh  requirements.txt  README.md
  archive/MYSUN/        <- you put info.json and image/ here (depth folders not needed, ~430 MB)
  codes/                prepare_data.py make_rhat.py train.py eval.py model.py ablation_study.py
  third_party/NIID-Net  <- created by setup.sh
  dataset/              <- created by run_all.sh
```

## Steps
1. Upload the package, then copy the dataset: `archive/MYSUN/info.json` and `archive/MYSUN/image/`
   (the Kaggle dataset is `thanhbnhphan/sun-rgbd-2d`).
2. Install a CUDA build of PyTorch first (see the comment in `requirements.txt`), then:
   ```
   bash setup.sh
   ```
3. Run everything (a GPU is assumed; use `DEVICE=cpu` to force CPU, which is far too slow for full scale):
   ```
   bash run_all.sh                 # or: nohup bash run_all.sh > run.log 2>&1 &
   ```
   Single steps: `bash run_all.sh data`, `rhat`, `train_e1`, `train_e3`, `eval`, `ablation`.
   Change settings with variables, e.g. `DEVICE=1 BATCH=32 bash run_all.sh train_e1`.

## What each step does
| step | script | output |
|---|---|---|
| data | `prepare_data.py` | `dataset/sun2d_yolo_noempty/` (YOLO format, empty-label images removed), `dataset_stats.json` |
| rhat | `make_rhat.py` | `dataset/sun2d_yolo_noempty_Rhat/` (same file names and labels; ~9.3k NIID-Net inferences; resumable) |
| train_e1 / train_e3 | `train.py` | `codes/runs/yolov8n_rgb|rhat/` with `weights/best.pt`, `loss_curve.png`, `hyperparams.json` |
| eval | `eval.py` | `codes/runs/eval/{rgb,rhat}/metrics_{val,test}.json` + PR curves / confusion matrices |
| ablation | `ablation_study.py` | `codes/runs/ablation_eval/ablation_optionA_sweep.csv` (NMS-IoU and confidence sweeps) |

## Target numbers (previous-year report, test split)
| | P | R | mAP@.5 | mAP@.5:.95 |
|---|---|---|---|---|
| E1 RGB -> RGB | 0.680 | 0.589 | 0.652 | 0.482 |
| E3 R_hat -> R_hat | 0.663 | 0.545 | 0.602 | 0.431 |

Small differences are expected: the random split here has the same seed but a different shuffling routine,
so the image counts (train 7,424 / val 932 / test 931 after removing empty-label images) differ slightly
from the report (7,446 / 918 / 923).

## Notes
- `make_rhat.py` converts NIID-Net's reflectance to sRGB for display (`adjust_image_for_display`), then resizes it
  back to the original image size so YOLO boxes stay aligned. The previous report does not say whether it used the
  linear or sRGB visualization, so this is a choice, not a verified match.
- NIID-Net is third-party research code (non-commercial licence), downloaded from its official repository; it is not modified.
- Changes to the senior's code: `train.py` (`--no-pretrained`, `--fraction`), `eval.py` (comment only),
  `ablation_study.py` (relative paths + arguments). `model.py` is unchanged.
