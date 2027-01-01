Replication_E3 (Offline NIID-Net R_hat + YOLOv8n)

[1] Test Metrics (1,100 images each)
Hard (4,811 instances): P=0.2854, R=0.2422, mAP50=0.1958, mAP50-95=0.1262 (mAP75=0.1289)
Soft (3,561 instances): P=0.3401, R=0.2742, mAP50=0.2349, mAP50-95=0.1676 (mAP75=0.1776)

[3] R_hat Generation
Script: make_rhat.py (weights: third_party/NIID-Net/pretrained_model/final.pth.tar)
NIID-Net input size: resize_input=True (default); landscape 4:3 uses h=240, w=320 (320x240), then bilinear resize back to (H, W).
Commands:
  python make_rhat.py --rgb_root ..\Datasets\newdataset\dataset\hard_yolo\hypersim_hard_yolo --rhat_root ..\Datasets\newdataset\dataset\hard_yolo\hypersim_hard_yolo_Rhat --device 0
  python make_rhat.py --rgb_root ..\Datasets\newdataset\dataset\soft_yolo\hypersim_soft_yolo --rhat_root ..\Datasets\newdataset\dataset\soft_yolo\hypersim_soft_yolo_Rhat --device 0

[4] Evaluation Settings
Weights used: best.pt (both Hard and Soft)
Test set size: 1,100 images (both Hard and Soft)
