# 影像處理期末專題:分解柔和陰影改善室內物件偵測

以 NIID-Net 的本質影像分解(反射率 R、陰影 S)搭配 YOLOv8n,在 SUN RGB-D(取最常見的 12 類)上做室內物件偵測。

## 資料夾

```
last_year/    去年的流程:prepare_data → make_rhat → train → eval → ablation(E1 / E3),report.pdf
this_year/    今年的端對端訓練:e2e-plan、e2e_model / e2e_loss / e2e_check / train_e2e、簡報
archive/      原始資料集(自行放入,不在 git 內)
dataset/      轉成 YOLO 格式的資料集(由程式產生,不在 git 內)
third_party/  NIID-Net 原始碼與預訓練權重(自行下載,不在 git 內)
```

`archive/`、`dataset/`、`third_party/` 和所有權重檔(`*.pt`、`*.pth.tar`)都被 `.gitignore` 排除,clone 之後要依下面步驟自己準備。

## 1. 安裝套件

```
pip install ultralytics pillow pyyaml pandas matplotlib numpy gdown
```

PyTorch 請先依自己的 CUDA 版本安裝(沒有 GPU 時用 CPU 版也能跑小子集,但全量訓練與 NIID-Net 轉換會非常慢)。例如:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 2. 準備資料集(SUN RGB-D 2D)

1. 從 Kaggle 下載 `thanhbnhphan/sun-rgbd-2d`。
2. 只需要其中的 `info.json` 和 `image/` 資料夾(`depth/`、`depth_bfx/` 不需要,約 430 MB),放成:

   ```
   archive/MYSUN/info.json
   archive/MYSUN/image/...
   ```
3. 轉成 YOLO 格式(在專案根目錄下):

   ```
   cd last_year
   python prepare_data.py
   ```

   它會取最常見的 12 類、以 seed 42 隨機切成 80/10/10、濾掉沒有標註的影像,輸出到
   `dataset/sun2d_yolo_noempty/`(`images/`、`labels/`、`data.yaml`、`dataset_stats.json`)。
   預期張數約為 train 7,424 / val 932 / test 931。

## 3. 準備 NIID-Net

NIID-Net 是第三方研究程式(非商業授權),放在 `third_party/NIID-Net`,不修改它的內容。

```
mkdir -p third_party
git clone --depth 1 https://github.com/zju3dv/NIID-Net third_party/NIID-Net
mkdir -p third_party/NIID-Net/pretrained_model
python -m gdown "https://drive.google.com/uc?id=160NzDEmC8okb6vgTNTyzmhaYa-Lqo-Ft" \
    -O third_party/NIID-Net/pretrained_model/final.pth.tar
```

- 預訓練權重 `final.pth.tar` 約 1 GB,來源是 NIID-Net 官方 README 的 Google Drive 連結(也提供百度網盤,提取碼見官方 README)。如果 `gdown` 被限流,請手動下載後放到上面的路徑。
- 本機使用的 NIID-Net commit 是 `2752b1d`。
- 不需要照 NIID-Net 的 `requirements.txt` 安裝舊版 PyTorch 1.7;`make_rhat.py` 會自己處理推論時用不到的 `visdom`。

檢查是否成功:

```
cd last_year
python make_rhat.py --limit 5 --splits test
```

應該會輸出 5 張反射率影像到 `dataset/sun2d_yolo_noempty_Rhat/images/test/`。這一步之後可以刪除,不影響其他流程。

## 4. 去年的流程(E1 / E3,僅供參考)

> 今年的實驗不再使用這套「離線轉換 R_hat 資料集」的做法,全部改用第 5 節的端對端流程。`last_year/` 保留作存檔,今年的程式不會呼叫它(只會讀 `last_year/yolov8n.pt`)。第 3 節的 `make_rhat.py --limit 5` 檢查只是為了確認 NIID-Net 能載入,不是今年流程的必要步驟。

在 `last_year/` 底下:

```
python make_rhat.py --device 0          # 產生 R_hat 資料集(約 9.3k 次推論,可中斷續跑)
python train.py --data ../dataset/sun2d_yolo_noempty/data.yaml --name yolov8n_rgb  --project runs
python train.py --data ../dataset/sun2d_yolo_noempty_Rhat/data.yaml --name yolov8n_rhat --project runs
python eval.py  --weights runs/yolov8n_rgb/weights/best.pt --data ../dataset/sun2d_yolo_noempty/data.yaml --name rgb
python ablation_study.py
```

`last_year/linux_package/` 是給 Linux/GPU 機器的打包版,`bash run_all.sh` 可一次跑完,說明見該資料夾的 `README.md`。

## 5. 今年的端對端訓練

計畫見 `this_year/e2e-plan.pdf`。NEM 凍結並使用官方權重,`IID_model` 隨機初始化、由我們訓練;只會從 `final.pth.tar` 讀取 NEM 的權重。所有實驗用同一套資料處理、優化器和評估,所以結果可以互相比較。在 `this_year/` 底下:

```
python e2e_check.py                                  # 梯度、凍結、RGB+S 初始化的檢查(CPU 可)
python train_e2e.py --mode RGB --name rgb_base       # 基準:純 RGB,不經過 NIID-Net
python train_e2e.py --mode R --name e5a              # E5-a
python train_e2e.py --mode RGB+S --name e5b          # E5-b
python train_e2e.py --mode R --no_intrinsic --name a1        # A-1
python train_e2e.py --mode R --warmup_epochs 0 --name a2     # A-2
```

快速冒煙測試(CPU):

```
python train_e2e.py --fraction 0.002 --val_fraction 0.01 --epochs 2 --warmup_epochs 1 --batch 4 --name smoke
```

輸出在 `this_year/runs/<name>/`(`results.csv`、`weights/best.pt`、`metrics_test.json`)。

目前狀態:程式與檢查已完成,尚無正式訓練結果;A-3(官方權重微調加蒸餾)未實作。正式訓練需要 GPU。

## 注意

- YOLOv8n 的 COCO 預訓練權重(`yolov8n.pt`)由 Ultralytics 自動下載。今年的程式預設讀 `last_year/yolov8n.pt`,檔案不存在時 Ultralytics 會嘗試下載到那個位置。
- 去年報告的目標數字(test):E1 mAP@.5:.95 = 0.482、E3 = 0.431。
