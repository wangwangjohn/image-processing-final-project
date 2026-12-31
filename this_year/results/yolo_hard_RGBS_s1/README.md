# Hard RGB+S (S Init = 1.0)

## Experiment Configuration

Dataset: Hypersim Hard Shading
Model: NIID-Net + YOLOv8n
Mode: RGB+S
S Channel Initialization: 1.0
Epochs: 20
Batch Size: 8
Image Size: 640
Warm-up Epochs: 5
Optimizer: AdamW
Seed: 42

## Validation Results

Best Epoch: 19
Best mAP50: 0.255600
Best mAP50-95: 0.181800

## Test Results

mAP50: 0.232290
mAP50-95: 0.162814
Precision: 0.338806
Recall: 0.302902

## Contents

- results.csv: training history
- metrics_test.json: test evaluation
- args.json: training configuration
- plots/: detection visualizations and analysis
- decomp/: reflectance and shading visualizations

## Checkpoints

best.pt and last.pt are stored separately
in Google Drive and are not included in this repository.
