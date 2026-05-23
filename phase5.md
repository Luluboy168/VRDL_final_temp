# Phase 5 v2：多技術疊加（失敗：-0.23 dB）

> **目標**：在 Phase 3 ensemble 基礎上疊加 4 個 zero/low-risk 技術衝高分  
> **結果**：Kaggle PSNR **40.3478**（比 Phase 3 倒退 **-0.23 dB**） ❌  
> **檔案**：`infer_ensemble_v2.py`

---

## 動機

Phase 4 證明「fine-tune 不可行」，所以改走 **test-time only** 路線——不訓練、不改模型，只動推論方式。

研究 agent 提出 4 個累積 expected gain +0.04~0.21 dB 的技術：

| 改進 | 預期 gain | 風險 |
|---|---|---|
| A. Patch-overlap mirror padding | +0.03-0.08 dB | 低 |
| B. TLC base_size sweep | +0.00-0.08 dB | 低 |
| C. 加 KBNet + MambaIR | +0.10-0.20 dB | 中（依賴外部資源） |
| D. EnsIR LSQ 加權 | +0.01-0.05 dB | 低 |

## 各技術詳解

### A. Patch-overlap Mirror Padding

**問題**：模型在 256×256 patch 邊界處因為缺乏鄰域 context，可能產生 artifact。

**做法**：把 256×256 input mirror-pad 到 320×320（每邊加 32 px 鏡像），跑模型，把 output 中央 256×256 剪回來。

```python
def mirror_pad_forward(model, x, pad=32):
    # x: (B, 3, 256, 256)
    x_padded = F.pad(x, [pad, pad, pad, pad], mode='reflect')  # (B, 3, 320, 320)
    y_padded = model(x_padded)
    return y_padded[..., pad:-pad, pad:-pad]  # crop back to 256
```

**理論上**：邊界 pixel 看得到更多 context，attention 計算更準。

**實際上**：可能因為 padding 破壞了 SIDD 真實雜訊的局部統計（雜訊與 mirror 後不對稱），反而傷害 PSNR。

### B. TLC Base_size Sweep

**Phase 1-4 的隱藏 bug**：TLC base_size=384 ≥ patch=256，內部 `F.adaptive_avg_pool2d(x, 1)` 等同於 global pool，**TLC 從第一天就是 no-op**。

**做法**：嘗試 factor < 1.0 的 base_size 真的 engage TLC 的 local windowing：

```python
factors = [0.5, 0.75, 0.875, 1.0, 1.25, 1.5, 1.75, 2.0]
# factor 0.5 → base_size=128，會真的把圖切成多個 128×128 local window 做 attention
```

對每個 model 跑 40-block val 找最佳 factor，存到 `weights/tlc_config.json`。

**理論上**：訓練時的 256×256 patch 確實切成更小 local window 計算 channel attention，可能更穩定。

**實際上**：模型沒有訓過 sub-256 local 統計，可能反而扭曲。

### C. 5 模型 Ensemble（失敗）

打算加 **KBNet**（CNN-attention 混合，paper 40.35）和 **MambaIR**（state-space model，paper 39.89）擴充到 5 模型。

**為什麼這兩個**：
- KBNet 跟現有 3 模型架構不太一樣
- MambaIR 是 state-space，跟 transformer/CNN 完全異質 → 最大化去相關

**結果**：
- **KBNet**：官方 Google Drive 的「KBNet 權重」是 Restormer 同檔（MD5 一致），真檔在 OneDrive/Baidu 要登入 → 跳過
- **MambaIR**：`mamba-ssm` 套件沒有 torch 2.11/cu128 prebuilt wheel；從源碼編譯需要系統裝 CUDA toolkit（WSL 沒裝）→ 跳過

→ **v2 實際還是 3 模型 ensemble，C 沒做到**。

### D. EnsIR LSQ Per-Pixel Weighting

**問題**：Phase 3 用 single scalar 權重 `(0.3, 0.4, 0.3)` 對所有 pixel 都一樣。但不同亮度 / 不同雜訊強度的 pixel 可能適合不同的 model mix。

**做法**（簡化版 EnsIR）：
- 把 noisy 像素值按 intensity 分 32 個 bin（0-7, 8-15, ..., 248-255）
- 對每個 bin，用該 bin 內的 (model_outputs, gt) pairs 解 constrained least squares：
  
  $$\min_w \|Yw - g\|^2 + \lambda\|w - 1/K\|^2 \quad \text{s.t.} \sum w_i = 1, w_i \geq 0$$

- 存成 `(bins, 3_channels, K_models)` 的 LUT
- 推論時：對每個 pixel 查 LUT 得到該 intensity bin 的最佳權重

```python
# 推論時：
for each pixel (r, c, channel):
    intensity_bin = noisy[r, c, channel] // 8
    w = lut[intensity_bin, channel]  # shape (K,) where K = num models
    out[r, c, channel] = sum(w[k] * model_outputs[k][r, c, channel] for k in range(K))
```

**理論上**：每個亮度區段都有量身定做的權重，總 PSNR 高於統一權重。

**實際上**：在小 reference set 上擬合的 LUT 可能 overfit 到 reference 分布，在 test 上反而表現差。

## v2 整體實作

### 主要 CLI Modes

```
--mode test          # 載入測試
--mode tlc-sweep     # 找最佳 TLC base_size 寫進 tlc_config.json
--mode sanity        # 40-block val 看 ensemble delta
--mode ensir-fit     # 用 1280 val blocks 算 EnsIR LUT
--mode weight-search # 5-model simplex grid search 當 fallback
--mode submit        # 完整 pipeline 跑 1280 benchmark blocks
```

### Submit 時優先順序

```
EnsIR LUT (如存在) → scalar weights JSON (如存在) → uniform 1/K
```

### Safety Rail

跟 Phase 2/3 一樣，submit 自動先跑 sanity，delta 負就 abort exit 3。

## 為什麼會掉 0.23 dB（最可能的原因）

我們沒實際 debug，但根據 v2 各組件特性推測：

### 假設 1：EnsIR LUT 過擬合

EnsIR LUT 是在 **同一個 val set**（1280 blocks）上 fit 出來的，然後又用同樣的 sanity check 看 delta。這是**內部一致**但**未必對 Kaggle test 一致**。

→ Val sanity 看到正 delta、Kaggle 卻負，是典型 overfit val 的症狀。

### 假設 2：TLC sweep 選錯 factor

`--mode tlc-sweep` 在 40-block val 上挑「local 最佳」factor，但 40 blocks 太小，雜訊很大。可能選到一個 val 偏好但 test 不偏好的 factor。

### 假設 3：Mirror padding + 已有 padding 衝突

NAFNet/Restormer/CGNet 內部本來就有 padding 處理。再加外層 mirror padding 可能造成雙重邊界 artifact。

### 假設 4：多技術交互作用

A + B + D 都是「微調」推論行為，組合起來可能放大彼此的偏誤。

## 該怎麼救？

**沒救（在這個時間點）**。Phase 3 的 40.5795 才是真正最佳。可以做的 debug：

1. **逐一 ablation**：
   - 只開 A → Kaggle 分數
   - 只開 B → Kaggle 分數
   - 只開 D → Kaggle 分數
   - 找出 -0.23 dB 主要來自哪
2. **檢查 EnsIR LUT**：在 .mat val 上看 EnsIR PSNR vs uniform PSNR 的差。如果 val 上 EnsIR 也比 uniform 差，就是 LSQ 數值問題；如果只在 Kaggle 上差，就是 overfit。
3. **跳過 D 重做**：只用 A+B + Phase 3 的 scalar weights `(0.3, 0.4, 0.3)`

但這些都會吃 Kaggle daily quota（每天 5 次），要謹慎。

## 如何執行（如果要重跑 v2）

```bash
cd ~/projects/vrdl_final
source .venv/bin/activate

python code/infer_ensemble_v2.py --mode test
python code/infer_ensemble_v2.py --mode tlc-sweep      # 寫 tlc_config.json
python code/infer_ensemble_v2.py --mode sanity         # 看 delta
python code/infer_ensemble_v2.py --mode ensir-fit      # 寫 ensir_lut.npz
python code/infer_ensemble_v2.py --mode weight-search  # 寫 ensemble_weights_v2.json
python code/infer_ensemble_v2.py --mode submit         # 產生 CSV
```

預設值（debug 後設定）：
- `--batch-size 16`（從 32 砍半，控 VRAM）
- `--bf16-heavy` 預設 False（純 fp32，零精度風險）

## 學到的東西

1. **「累積多個小 gain」不等於「總 gain 是加總」**：技術會交互
2. **EnsIR 之類 data-driven 加權需要更大的 reference set**：320 pairs / 1280 blocks 容易過擬合
3. **TLC 不是萬用**：模型訓練時就決定了適合的 base_size，硬調不一定有用
4. **Mirror padding 是雙刃劍**：對某些任務有效，對 SIDD 不知道
5. **多技術疊加要逐一 ablate**：直接全開，失敗後無法歸因
6. **Reference Kaggle = 真理**：本機 val 怎麼算都不準，只有 Kaggle 分數算數

## 結論

**Phase 3 的 40.5795 是本專案目前最佳。Phase 5 v2 整體失敗。**

剩下未試的可能突破方向：
- **Self-distillation（Phase 7）**：用 Phase 3 ensemble 輸出當 pseudo-clean labels 再訓練
- **Stacking meta-learner**：訓練一個小 UNet 學 3 個 model output 的最佳組合
- **RNSD noise-synthesis data augmentation**：diffusion 路線唯一有正評分證據的方法

但每個都有 overfitting 320 pairs 的風險，且 expected gain 都 < 0.2 dB。

**現實判斷**：剩下 17 天，把時間花在簡報 / 報告比追加 0.1 dB CP 值高得多。
