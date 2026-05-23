# Phase 1：NAFNet Pretrained Baseline

> **目標**：用官方預訓練 NAFNet-width64 直接對 Kaggle 測試集推論，取得保底金牌。  
> **結果**：Kaggle PSNR **40.3677**（金牌 top 10 = 25 pts ✓）  
> **檔案**：`infer_baseline.py`

---

## 為什麼選 NAFNet

[NAFNet (ECCV 2022)](https://github.com/megvii-research/NAFNet) 是 SIDD 上最強的開源 baseline 之一：
- 官方在論文中報告 SIDD-sRGB **40.30 dB**（width64 變體）
- 公開預訓練權重（Google Drive）
- 程式碼基於 BasicSR 框架，模組化好擴充
- 架構簡潔（不用 attention、normalization、激活函數的「No-Attention No-Activation Free Network」）

## 核心概念

### 1. 圖像去噪任務形式化

給定 noisy block `x ∈ [0,255]^(256×256×3)`，輸出去噪後的 `ŷ`，目標是 PSNR 最大化：

$$
\text{PSNR}(\hat{y}, y) = 10\log_{10}\frac{255^2}{\text{MSE}(\hat{y}, y)}
$$

PSNR 是 L2 metric，理論上 **MMSE 估計器是最優解**（這也是後面我們判斷 diffusion 不適合的關鍵）。

### 2. NAFNet 架構

- U-Net-like encoder-decoder
- 4 個 encoder stages（block 數量 [2,2,4,8]）
- 12 個 middle blocks
- 4 個 decoder stages（block 數量 [2,2,2,2]）
- 每個 NAFBlock：LayerNorm → Conv → SimpleGate（替代 GELU）→ SCA（Simplified Channel Attention）

### 3. TLC（Test-time Local Converter）

NAFNet 訓練時用 256×256 patch，但有些 global 操作（如 channel attention）在大圖推論時統計分佈會偏移。TLC 在推論時把 global 操作改成 local windows：

```python
class NAFNetLocal(Local_Base, NAFNet):
    def __init__(self, *args, train_size=(1,3,256,256), **kwargs):
        Local_Base.__init__(self)
        NAFNet.__init__(self, *args, **kwargs)
        # base_size = 訓練尺寸的 1.5 倍 = (384, 384)
        self.convert(base_size=(384, 384), train_size=train_size)
```

**⚠️ 雷區**：當測試 patch (256) ≤ base_size (384) 時，TLC 內部會 fall through 到 global pool，等於沒套用。Phase 1-4 一直都是 no-op，Phase 5 v2 才嘗試用 factor < 1.0 真的 engage TLC。

### 4. EMA Weights Fallback

NAFNet 訓練時通常會存兩種權重：
- `params`：當前 step 的權重
- `params_ema`：指數移動平均（通常 PSNR 高 0.05-0.10 dB）

但官方釋出的 width64 checkpoint **只有 `params`**，沒有 `params_ema`。程式碼用 fallback 邏輯處理：

```python
state = ckpt.get('params_ema', ckpt.get('params', ckpt))
```

## 實作細節

### Submission CSV 格式

Kaggle 要求每個 block 用 base64 編碼：

```python
import base64
# block: numpy array, shape (256, 256, 3), dtype uint8
b64_str = base64.b64encode(block.tobytes()).decode('ascii')
# CSV: ID,BLOCK (1280 rows + 1 header)
```

每個 block 編碼後是 **262144 字元**（196608 bytes × 4/3）。

### 推論精度

- Forward：`torch.cuda.amp.autocast(dtype=torch.float16)` 加速
- Output：clamp(0,1) → ×255 → round → uint8
- 因為單模型 single forward，沒有累加問題，不需要 float64

### Pre-flight Sanity Check

在跑 1280 blocks 之前，先在 8 個 validation block 上算 PSNR vs GT，確認模型載對了：

```python
# 預期：~40.3 dB
val_psnr = compute_psnr(model(val_noisy), val_gt)
assert val_psnr > 39, f"PSNR too low: {val_psnr}"
```

## 如何執行

```bash
cd ~/projects/vrdl_final
source .venv/bin/activate
python code/infer_baseline.py
# 輸出 submissions/SubmitSrgb_phase1_baseline.csv
```

## 結果分析

| 指標 | 數值 |
|---|---|
| Validation PSNR (32 blocks，image 0) | 41.072 dB |
| **Kaggle leaderboard PSNR** | **40.3677 dB** |
| 評分 tier | 金牌 top 10 = 25 pts |
| 推論時間 | 36.6 秒 |

**Val PSNR 比 Kaggle 高 ~0.7 dB**：因為 32-block sample 都是 image 0，比 Kaggle 整體分布簡單。這個 val→Kaggle gap 後面很多次都重複出現。

## 學到的東西

1. **預訓練模型本身就很強**：完全不用訓練就拿到金牌
2. **TLC 在 patch=train_size 時沒效果**：要寫進 Phase 5 才發現
3. **Submission 格式比想像中複雜**：CSV byte order、base64、quantization 順序都要對
4. **驗證集和測試集分布不同**：local val PSNR 不能直接信，要看 Kaggle 實際分數
