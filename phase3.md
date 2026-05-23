# Phase 3：3 模型 Ensemble（top-3 入袋）

> **目標**：用架構不同的多個模型做 ensemble，藉由「誤差去相關」突破單模型上限  
> **結果**：Kaggle PSNR **40.5795**（+0.21 dB over Phase 1，top-3 = **40 pts** ✓）  
> **檔案**：`infer_ensemble.py`  
> **本專案目前最佳成績**

---

## 為什麼選這條路（在 Phase 2 失敗之後）

Phase 2 的 TTA 失敗教會我們：對同一模型做不同 view 的平均，**誤差是相關的**（都是同一個 NAFNet 在不同方向上犯類似錯）。

要真正去相關，需要 **不同架構** 的模型對同一張圖獨立預測，然後平均。這叫 **model ensemble**。

## 核心概念：誤差去相關

假設兩個模型對同一個 pixel 的誤差 $e_1, e_2$ 都是零均值，variance $\sigma^2$。平均後：

$$
\text{Var}(\frac{e_1 + e_2}{2}) = \frac{\sigma^2 + \sigma^2 + 2\rho\sigma^2}{4} = \frac{(1+\rho)\sigma^2}{2}
$$

- 如果 $\rho = 1$（完全相關，例如同一個 model 不同 view）：variance 不變
- 如果 $\rho = 0$（獨立）：variance 砍半 → PSNR +1.5 dB
- 如果 $\rho < 1$（部分相關，現實情況）：variance 介於兩者

**架構越不同，$\rho$ 越低，ensemble 越有效**。

## 選擇 3 個模型

| Model | Year/Venue | Paper PSNR | 架構特性 |
|---|---|---|---|
| **NAFNet-width64** | ECCV 2022 | 40.30 | Pure CNN + SimpleGate/SCA |
| **Restormer** | CVPR 2022 | 40.02 | Multi-head transformer + GDFN |
| **CGNet (CascadedGaze)** | TMLR 2024 | 40.39 | CNN + Cascaded Gaze module |

選擇邏輯：
- 3 個都有官方 SIDD 預訓練權重
- 架構代表 3 個不同典範：純 CNN / Transformer / 混合 attention
- Paper 都報告 PSNR > 40 dB

## 實作細節

### 1. 3 個 model 同時駐留 VRAM

```python
nafnet = build_nafnet().eval().cuda()      # 0.46 GB
restormer = build_restormer().eval().cuda()  # 0.11 GB
cgnet = build_cgnet().eval().cuda()         # 0.48 GB
# 總計約 1.05 GB，5090 32 GB 綽綽有餘
```

⚠️ 各 model 的 config 必須**精確對應 checkpoint**：
- Restormer SIDD 用 `LayerNorm_type='BiasFree'`（不是 WithBias！Gaussian denoising 才用 WithBias）
- CGNet 用 `GCE_CONVS_nums=[3,3,2,2]`、`width=60`

### 2. 預載整個 benchmark 進 GPU

避免每個 batch 都做 host→device 傳輸：

```python
bench = scipy.io.loadmat('BenchmarkNoisyBlocksSrgb.mat')
bench_gpu = torch.from_numpy(bench).cuda()  # (40, 32, 256, 256, 3) uint8, ~240 MB
```

### 3. Batch 推論

```python
for start in range(0, 1280, batch_size):
    end = min(start + batch_size, 1280)
    x_batch = bench_gpu_flat[start:end]  # (B, 3, 256, 256) uint8
    out = ensemble_forward(models, weights, x_batch)
    out_buffer[start:end] = out
```

### 4. Ensemble 數學

```python
@torch.no_grad()
def ensemble_forward(models, weights, x_uint8):
    x = x_uint8.float() / 255.0
    accum = torch.zeros_like(x, dtype=torch.float64)
    for model, w in zip(models, weights):
        y = model(x).float()  # fp32 forward
        accum += y.double() * w  # float64 累加
    accum /= sum(weights)
    accum.clamp_(0, 1).mul_(255.0)
    return accum.round().to(torch.uint8)
```

**關鍵**：
- 所有累加在 **float64**（避免 fp32 精度累積誤差）
- 量化（clamp、×255、round、uint8）**只在最後做一次**
- 中間絕不轉 uint8

### 5. Weight Search

用 simplex grid search 找最佳權重 $(\alpha, \beta, \gamma)$ where $\alpha + \beta + \gamma = 1$：

```python
# step 0.1, constraint sum=1
# 共 66 個組合: (0,0,1), (0,0.1,0.9), ..., (1,0,0)
best_psnr = 0
for alpha in np.arange(0, 1.05, 0.1):
    for beta in np.arange(0, 1.05 - alpha, 0.1):
        gamma = 1 - alpha - beta
        psnr = compute_val_psnr(alpha, beta, gamma)
        if psnr > best_psnr:
            best_weights = (alpha, beta, gamma)
```

Phase 3 最終用 **`(0.30, 0.40, 0.30)`**（NAFNet, Restormer, CGNet）。

### 6. Safety Rail（從 Phase 2 學到）

`--mode submit` 一定先跑 sanity，delta 負就 abort：

```python
delta = ensemble_psnr - best_single_psnr
if delta < 0:
    print(f"[ABORT] Negative delta {delta:.3f} dB")
    sys.exit(3)
```

## 如何執行

```bash
cd ~/projects/vrdl_final
source .venv/bin/activate

# 1. 確認 3 模型載入正常
python code/infer_ensemble.py --mode test

# 2. 看 1/3 uniform 的 val PSNR
python code/infer_ensemble.py --mode sanity

# 3. Grid search 最佳權重
python code/infer_ensemble.py --mode weight-search

# 4. 用最佳權重產 CSV
python code/infer_ensemble.py --mode submit
```

## 結果分析

| 設定 | Val PSNR | Kaggle PSNR |
|---|---|---|
| NAFNet 單獨（Phase 1） | 40.010 | 40.3677 |
| Restormer 單獨 | 40.032 | (沒單獨提交) |
| CGNet 單獨 | 40.021 | (沒單獨提交) |
| **Ensemble (0.3/0.4/0.3)** | **40.254** | **40.5795** |
| Ensemble delta vs best single | +0.21 dB | +0.21 dB |

**Phase 3 達成 top-3 (40 pts)**，距離滿分 50 pts 還差 +0.98 dB。

## 為什麼有效

對比 Phase 2（TTA 失敗）：

| | Phase 2（同模型 TTA） | Phase 3（不同模型 ensemble） |
|---|---|---|
| 誤差相關性 | 高（同一模型）→ ρ ≈ 0.9 | 中（不同架構）→ ρ ≈ 0.5 |
| 平均 8 個 view 期望 variance | 0.95σ² | 0.75σ² |
| 實測 PSNR 變化 | -0.4 dB | +0.21 dB |

**架構差異 > view 差異**，這就是 Phase 3 有效而 Phase 2 失敗的根本原因。

## 學到的東西

1. **Architectural diversity beats view diversity**
2. **Config 對齊很重要**：Restormer 的 `LayerNorm_type` 差一點就全錯
3. **Float64 累加是強制要求**：fp32 ensemble 會輕微吃掉 0.01-0.05 dB
4. **Safety rail 防 Kaggle quota 浪費**：自動 abort 比手動小心管用
5. **5090 VRAM 大到 3 模型同時駐留沒壓力**：架構上的限制比想像中寬鬆
