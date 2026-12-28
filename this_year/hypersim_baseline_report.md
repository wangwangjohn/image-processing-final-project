# Hypersim 少物件室內資料集建置與 Soft / Hard Shading 基準實驗報告

> **專題主題**：以本質影像分解（NIID-Net）搭配 YOLOv8n 改善室內物件偵測  
> **實驗階段**：Hypersim 少物件資料集建置、Soft / Hard Shading 自動分類、純 RGB YOLOv8n 基準（Baseline）對照實驗  
> **日期**：2026-12-27

---

## 1. 研究動機與資料集設計

過去在 SUN RGB-D 上進行室內偵測實驗時，面臨兩個主要限制：
1. 真實掃描影像場景雜亂（單張常含 10～20+ 重疊物件）、解析度與畫質不一；
2. 缺乏 Ground Truth 反射率（$R$）與光照（$S$），只能靠雙邊濾波近似光照層來估計陰影軟硬度，容易受到物體表面高對比紋理（如磁磚、海報、書架）汙染。

因此本階段改採 **Apple Hypersim**（Roberts et al., ICCV 2021）全部 457 個公開 V-Ray 物理渲染室內場景（解析度 1024×768），建立乾淨可控的 **少物件 × Soft / Hard Shading** 對照基準：

* **物件數量篩選**：從全庫 74,619 張公開影格中，排除背景結構類別（`wall`, `floor`, `ceiling`, `otherstructure`, `otherfurniture`, `otherprop`），僅保留每張含 **1～8 個前景物件**的稀疏室內視角，並取前 12 個最常見室內類別（共篩出 **23,156 張**）。
* **12 個偵測類別**：`chair`, `lamp`, `window`, `table`, `cabinet`, `pillow`, `blinds`, `sofa`, `door`, `counter`, `books`, `picture`。
* **嚴格跨房間切分（Scene-level Split）**：完全沿用 Hypersim 官方場景切分（365 間訓練房 / 46 間驗證房 / 46 間測試房），確保同一房間的相鄰影格絕不跨集洩漏。
* **同步保留 Ground Truth 光影圖**：每張圖皆附帶官方 V-Ray 輸出的 `gt_reflectance`（$R_{\text{GT}}$）與 `gt_illumination`（$S_{\text{GT}}$），便於後續評估本質影像分解品質。

---

## 2. Soft vs Hard Shading 自動分類方法與文獻支持

### 2.1 分類演算法設計（`this_year/split_soft_hard_shading.py`）
直接讀取 Hypersim 的 Ground Truth 漫射光照圖 `diffuse_illumination.jpg`（$S_{\text{GT}}$），步驟如下：
1. 轉為灰階亮度 $Y_S \in [0, 1]$，縮放至 `256×192` 以抑制壓縮微雜訊；
2. 在對數域計算空間梯度強度：
   $$g(x, y) = \left\| \nabla \log\big(Y_S(x, y) + 0.05\big) \right\|_2$$
3. 取全圖梯度的 **第 98 百分位** 作為 `hardness_score`：
   * **對數域具曝光不變性**：由 $I = R \cdot S \Rightarrow \log I = \log R + \log S$，對數梯度反映乘性陰影比值的變化率，不受房間整體明暗影響；
   * **零紋理汙染**：直接作用於 $S_{\text{GT}}$，與物體材質花紋完全解耦；
   * **第 98 百分位鎖定局部硬陰影**：避免大片平坦牆面稀釋局部銳利投射陰影的訊號。

### 2.2 嚴格等量切分結果（剔除模糊邊界）
在每個 split（`train` / `val` / `test`）內依 `hardness_score` 排序，取最軟與最硬各半，並剔除中間模糊地帶（`reserved`），使兩份資料集張數與切分比例 **100% 對等（完美 80 / 10 / 10）**：

| 資料集 | Train（80%） | Val（10%） | Test（10%） | 總張數 | Train `hardness_score` 區間 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **`hypersim_soft_yolo`** | 8,800 | 1,100 | 1,100 | **11,000** | $\le 0.4239$ |
| **`hypersim_hard_yolo`** | 8,800 | 1,100 | 1,100 | **11,000** | $\ge 0.4478$ |
| `reserved`（邊界剔除） | 621 | 491 | 44 | 1,156 | $(0.4239,\ 0.4478)$ |

### 2.3 相關文獻依據
* **Kovacs et al. (CVPR 2017)**, *Shading Annotations in the Wild (SAW)*：於室內影像明確區分 Smooth Shading（柔陰影）與 Shadow Boundaries（硬陰影不連續邊界），並以梯度特徵辨識陰影不連續處。
* **Roberts et al. (ICCV 2021)**, *Hypersim*：透過 V-Ray 物理分解提供無紋理汙染的 Ground Truth `diffuse_illumination` 與 `diffuse_reflectance`。
* **Land & McCann (JOSA 1971)**, *Lightness and Retinex Theory* & **Barrow & Tenenbaum (1978)**：奠定 $I = R \cdot S$ 與對數域梯度 $\nabla \log S$ 之曝光不變性與平滑／跳變理論基礎。
* **Luo et al. (CVPR 2020)**, *NIID-Net*：本專題核心分解模型，利用表面法向量與漫射陰影平滑先驗分離 $R$ 與 $S$。

---

## 3. 純 RGB Baseline（YOLOv8n, 30 Epochs）實驗結果

### 3.1 實驗設定
* **模型與模式**：`this_year/train_e2e.py --mode RGB`（純 YOLOv8n，不經過 NIID-Net，與後續 `R` / `RGB+S` 共用同一套資料管線與評估器）
* **超參數**：`epochs=30`, `batch=8`, `imgsz=640`, `AdamW (lr=1e-4, weight_decay=5e-4)`, `val_every=2`, `seed=42`, 資料增強僅水平翻轉
* **硬體與耗時**：RTX 3050 Laptop (4 GB)，`soft_rgb_30ep` 耗時 1h43m、`hard_rgb_30ep` 耗時 1h41m

### 3.2 總體測試集表現對照（Test Split, 各 1,100 張，使用最佳權重 `best.pt`）

| 評估指標 | **`soft_rgb_30ep`** | **`hard_rgb_30ep`** | 差異（Hard − Soft） |
| :--- | :---: | :---: | :---: |
| **mAP@0.5** | **0.2543** | 0.2426 | `-0.0117` |
| **mAP@0.5:0.95** | **0.1766** | 0.1652 | `-0.0114` |
| **Precision** | 0.3214 | **0.3715** | `+0.0501` |
| **Recall** | **0.3328** | 0.2838 | **`-0.0490`** |
| **Mean IoU**（conf ≥ 0.25） | **0.7200** | 0.7097 | `-0.0103` |
| **Median IoU**（conf ≥ 0.25） | 0.8361 | **0.8645** | `+0.0284` |
| **IoU ≥ 0.50 比例** | **77.9%** | 76.2% | `-1.7%` |
| **IoU ≥ 0.75 比例** | 62.1% | **63.3%** | `+1.2%` |

### 3.3 各類別 Test AP@0.5:0.95 詳細比較

| 類別 | `soft_rgb_30ep` | `hard_rgb_30ep` | 差異（Hard − Soft） |
| :--- | :---: | :---: | :---: |
| `chair` | **0.3445** | 0.2494 | `-0.0951` |
| `table` | **0.2000** | 0.0997 | `-0.1003` |
| `cabinet` | **0.1432** | 0.0792 | `-0.0640` |
| `picture` | **0.3711** | 0.3051 | `-0.0660` |
| `door` | **0.0460** | 0.0033 | `-0.0427` |
| `sofa` | **0.3116** | 0.2786 | `-0.0330` |
| `books` | **0.0381** | 0.0290 | `-0.0091` |
| `blinds` | **0.0499** | 0.0455 | `-0.0044` |
| `counter` | **0.2440** | 0.2420 | `-0.0020` |
| `lamp` | 0.1629 | **0.2075** | `+0.0446` |
| `window` | 0.0650 | **0.1146** | `+0.0496` |
| `pillow` | 0.1434 | **0.3284** | `+0.1850` |

### 3.4 訓練收斂與過擬合診斷
* **最佳驗證點皆落在 Epoch 10**：
  * `soft_rgb_30ep`：Epoch 10 達最高點（`val mAP50 = 0.2790`, `val mAP50-95 = 0.2020`, `L_det = 2.4839`），之後至 Epoch 30 訓練 `L_det` 續降至 `1.8574`，但 `val mAP50-95` 回落至 `0.1692`。
  * `hard_rgb_30ep`：Epoch 10 達最高點（`val mAP50 = 0.2651`, `val mAP50-95 = 0.1939`, `L_det = 2.6560`），之後至 Epoch 30 訓練 `L_det` 續降至 `1.9783`，但 `val mAP50-95` 回落至 `0.1527`。
* **過擬合主因**：
  1. `train_e2e.py` 目前採固定學習率（無 Cosine LR decay），且資料增強僅有水平翻轉；
  2. Hypersim 同一個訓練場景內連續軌跡影格相似度高，而驗證／測試集皆為完全未見過的新房間（scene-level split），容易在 10 epoch 後過度記憶訓練場景特徵。

---

## 4. 結論與後續實驗建議

### 主要結論
1. **硬陰影顯著增加純 RGB 偵測器的漏檢率**：在完全對等的 11,000 張少物件資料與訓練條件下，`hard` 組的 Recall 較 `soft` 組下降 **4.9%**（`0.3328 → 0.2838`），整體 mAP@0.5 與 mAP@0.5:0.95 皆下降約 **1.1～1.2%**，且大型家具（`table` `-0.100`、`chair` `-0.095`、`cabinet` `-0.064`）受硬陰影衝擊最為顯著。
2. **模型定位準確度佳，主要瓶頸在跨房泛化與細小類別**：已配對物件之 Mean IoU 達 **0.71～0.72**、Median IoU 達 **0.84～0.86**；整體 mAP 受 `books`、`blinds`、`door` 三個低辨識度類別及 Epoch 10 後的過擬合所限。
3. **本資料集已具備良好實驗區辨度**：清楚拉出 Soft vs Hard 基準差距，可作為後續驗證 NIID-Net 端對端陰影分解（`R` / `RGB+S`）是否能有效彌補陰影干擾的可靠基準。

### 後續實驗建議
1. **抑制過擬合（選擇性先做）**：於 `train_e2e.py` 加入 Cosine LR decay 與基礎縮放／色彩增強，提升跨房間泛化 mAP。
2. **執行端對端分解對照實驗（E5-a / E5-b）**：在相同的 `hypersim_soft_yolo` 與 `hypersim_hard_yolo` 上訓練 `--mode R` 與 `--mode RGB+S`（因 10 epoch 左右即達峰，可先設 15～20 epochs 節省時間），比較是否能提升 Recall 與 mAP。
3. **利用 Hypersim GT 光影圖做深度分析**：利用資料集內附的 `gt_reflectance` 與 `gt_illumination`，定量評估 `IID_model` 學出的 $\hat{R}, \hat{S}$ 品質，並可視需要建立 GT Oracle 上限對照組。

---

## 5. 產出檔案與圖表索引

* **雲端上傳資料集**：`upload/dataset/soft_yolo.zip`（3.76 GiB）、`upload/dataset/hard_yolo.zip`（4.73 GiB）
* **Soft Baseline 結果**：`this_year/runs/soft_rgb_30ep/`
  * 訓練曲線：`plots/training_curves.png`
  * 各類別 AP：`plots/per_class_ap.png`
  * IoU 分布：`plots/iou_distribution.png`、`plots/iou_summary.json`
  * 最佳模型 RGB 預測對比：`plots/predictions_grid.png`、`plots/predictions/*.jpg`
* **Hard Baseline 結果**：`this_year/runs/hard_rgb_30ep/`
  * 訓練曲線：`plots/training_curves.png`
  * 各類別 AP：`plots/per_class_ap.png`
  * IoU 分布：`plots/iou_distribution.png`、`plots/iou_summary.json`
  * 最佳模型 RGB 預測對比：`plots/predictions_grid.png`、`plots/predictions/*.jpg`
* **資料準備與繪圖腳本**：`this_year/prepare_hypersim.py`、`this_year/split_soft_hard_shading.py`、`this_year/plot_e2e_results.py`
