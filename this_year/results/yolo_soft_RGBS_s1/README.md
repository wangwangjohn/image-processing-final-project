# Soft RGB+S (S-init 1.0, 20 epochs)

Dataset: Hypersim Soft Shading (train/val/test = 8800/1100/1100)
Model: NIID-Net + YOLOv8n
Mode: RGB+S
S first-convolution initialization: 1.0
Epochs: 20; Warm-up: 5; Batch size: 8; Image size: 640
LR_IID / LR_YOLO: 0.0001 / 0.0001; Beta: 1.0; Seed: 42

Best validation epoch: 10
Best validation mAP50-95: 0.209700
Test mAP50: 0.250482
Test mAP50-95: 0.176943
Test precision: 0.309091
Test recall: 0.334272

Results contain metrics, plots and decomposition visualizations.
Model weights best.pt / last.pt are stored separately on Google Drive.
Training used the independent resume-capable train_e2e_colab.py variant; retain it for reproducibility.
