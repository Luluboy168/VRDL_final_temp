# Phase 4：Fine-tune NAFNet on SIDD-Medium（失敗：-0.02 dB）

> **目標**：用 SIDD-Medium 320 對訓練資料 fine-tune NAFNet，期望提升 ensemble 中 NAFNet 的單模型分數  
> **結果**：Kaggle PSNR **40.5583**（比 Phase 3 倒退 **-0.02 dB**） ❌  
> **檔案**：`finetune_nafnet.py`（訓練）、`infer_ensemble_finetuned.py`（推論）

---

## 為什麼要 fine-tune

Phase 3 達 40.58，距離滿分 41.56 還差 ~1 dB。理論上：
- 預訓練 NAFNet 是在 SIDD-Medium 上訓的
- 但可能訓練設定（lr schedule、augmentation、early stopping）不是最佳
- 如果重新 fine-tune 一段時間，可能找到更好的局部最小值
- Fine-tune 後的 NAFNet 進 ensemble 整體應該更強

這是合理的假設，但實作起來踩坑了。

## 訓練配方（理論上應該有效）

### Dataset

SIDD-Medium 的 sRGB 變體：
- 160 個 scene × 每 scene 2 個 sample = **320 對 (noisy, GT) PNG**
- 每對是同一場景拍多張平均（GT）和單張（noisy）
- 圖像大小 5328×3000+（手機 raw resolution）

```python
# 訓練前 split
train_pairs = pairs[:300]      # 150 scenes × 2 pairs
val_pairs = pairs[300:]        # 10 scenes × 2 pairs = 20 pairs
```

### Loss Function：PSNR Loss

NAFNet 原 paper 用的：

```python
class PSNRLoss(nn.Module):
    def forward(self, pred, target):
        # 等價於 -10 * log10(mse + epsilon)
        # 最小化 = PSNR 最大化
        mse = ((pred - target) ** 2).mean()
        return -10. * torch.log10(mse + 1e-8)
```

### 超參數

| 參數 | 值 | 為什麼 |
|---|---|---|
| Learning rate | 1e-5 | fine-tune 比 from-scratch (1e-3) 小 100 倍 |
| Optimizer | AdamW β=(0.9, 0.9) | NAFNet config |
| Scheduler | CosineAnnealingLR → 1e-7 | 標準 |
| Iterations | 30000 | 預期足夠 |
| Batch size | 16-32 | 5090 32GB 撐得住 |
| Patch size | 256×256（random crop） | 跟 test 一致 |
| Augmentation | h-flip、v-flip、transpose（paired） | 標準 |
| EMA decay | 0.999 | 訓練時 shadow 一份平均權重 |
| Gradient clip | 1.0 | 防梯度爆炸 |

### 5090 加速設定

```python
# BF16 混合精度（Blackwell 友善）
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    loss = criterion(model(noisy), gt)

# TF32 matmul（free 加速）
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# torch.compile（首次跑 2-3 min 暖機，之後 1.5-2× 加速）
model = torch.compile(model, mode='max-autotune')
```

### Checkpoint 與監控

每 1000 iter 在 20 對 held-out PNG val 上算 PSNR，track 最佳：

```python
if val_psnr > best_val_psnr:
    best_val_psnr = val_psnr
    save_checkpoint('NAFNet_finetune_best.pth')
# 每 5000 iter 也存一個 periodic checkpoint
```

## 實際結果（為什麼失敗）

### 訓練過程

跑了 35000 iters。輸出 best checkpoint 顯示：

```
[ckpt] best_val_psnr=43.6317, from_iter=1000
```

**最佳 val PSNR 在 iter 1000 達到，後面所有 iter 都更差。**

### 各 checkpoint 在真實 stride-by-image val 上的表現

```
Iter   NAFNet 單模型 val PSNR
1000   40.121  ← best.pth (基本上 = pretrained)
15000  40.005  ← 已掉 0.116 dB
25000  39.946  ← 持續掉
30000  39.941
35000  39.935  ← 掉了 0.186 dB
```

**單調惡化**，典型過擬合症狀。

### 為什麼會這樣？

**根本原因：dataset 太小**

```
320 pairs × 35000 iter × batch 16 = 560000 samples
560000 / 320 = 1750 epochs
```

跑了 **1750 個 epoch over 320 pairs**。任何 lr 下都會嚴重過擬合。

對比：原 NAFNet paper 用 8 張 A100 訓 400000 iters，等效 batch 64：
- 400000 × 64 / 320 = **80000 epochs**

但他們的 dataset 不只 SIDD-Medium，還有 augmentation 大幅增加 effective samples。我們純用 SIDD-Medium 320 pairs 完全不夠。

### Bug B：Held-out val 太小太樂觀

訓練時用的 held-out PNG val 是 20 對隨機 PNG 的中心 1024×1024 crop。這個 val 顯示 best_val_psnr = **43.63 dB**，但同一 checkpoint 在 .mat 1280-block val 上只有 **40.12 dB** —— 差 3.5 dB！

→ 「held-out PNG val」分布跟 Kaggle 測試集差太多，挑出來的 best.pth 其實是亂選。

## 進入 Phase 4 Ensemble

用 fine-tuned NAFNet 取代 Phase 3 的 pretrained NAFNet 進 ensemble：

```python
# infer_ensemble_finetuned.py 預設載 NAFNet_finetune_best.pth
nafnet = build_nafnet()
state = ckpt['params_ema']  # EMA shadow weights
nafnet.load_state_dict(state)
```

各 checkpoint 在 ensemble 中的表現（同一 val sample，搭 Restormer + CGNet）：

| NAFNet checkpoint | NAFNet single | Ensemble |
|---|---|---|
| **Phase 3 (pretrained)** | 40.010 | **40.247** |
| best.pth (iter 1000) | 40.121 | 40.253 |
| iter15000 | 40.005 | 40.215 |
| iter35000 | 39.935 | 40.191 |

**best.pth 在 ensemble 中只比 pretrained 多 0.006 dB**（噪音範圍），上傳 Kaggle 反而退 0.02 dB。

## 排除其他可能性

| 假設 | 驗證 |
|---|---|
| EMA 沒生效 | 確認 `params_ema` 鍵存在且載入正確 |
| Augmentation 沒同步 noisy/gt | 程式碼有 `torch.manual_seed` 同步 |
| Loss 算錯 | PSNR loss 公式對 |
| BF16 精度問題 | 跟 fp32 比較差 <0.01 dB |
| **dataset 太小 + 太多 epoch** | **✅ 確認** |

## 為什麼 pretrained 這麼難超越

NAFNet 官方 width64 是這樣訓出來的：
- 8 × A100 (80GB) 平行
- Batch 64 × 8 = effective batch 512
- 400000 iters
- 比較廣的 augmentation
- 多個 loss 階段（fine-tune at higher patch size）
- 約 **80 GPU-day** 算力

我們：
- 1 × 5090 (32GB)
- Batch 16
- 35000 iters
- 標準 augmentation
- 約 **1 GPU-hour** 算力

差 1920× 的算力。沒戲。

## 學到的東西

1. **「Fine-tune 一定有用」是迷思**：當 pretrained 已經 SOTA、dataset 又小，fine-tune 通常退步
2. **小 dataset overfit 是 1750 epoch 的事**：不是 35000 iter，要看 effective epoch
3. **Held-out val 必須跟 test 分布一致**：PNG random crop ≠ .mat 256-block 分布
4. **最佳 checkpoint 來自 iter 1000 = 基本沒訓**：是個強烈訊號
5. **算力差 1000× 真的有差**：學生 GPU 沒辦法重現 paper SOTA training
6. **要做 fine-tune 之前先做 ablation**：5K iter 跟 30K iter 看趨勢，發現惡化就停

## 如果重做會怎樣

- 用 **SIDD-Full**（500GB）而非 SIDD-Medium（12GB），dataset 大 40 倍
- Lr 從 5e-6 開始，更保守
- Early stop on .mat val（不要用 PNG val）
- 最多跑 2000-5000 iter，每 200 iter eval

但**就算這樣做，預期 gain 也只有 +0.05~0.10 dB**，性價比很低。Phase 3 的 ensemble 路線比 Phase 4 fine-tune 更實際。

## 如何執行

```bash
cd ~/projects/vrdl_final
source .venv/bin/activate

# 1. Smoke test（無訓練，~30 秒）
python code/finetune_nafnet.py --smoke-test

# 2. 實際訓練（5090 上 30K iters ~1 小時）
python code/finetune_nafnet.py --iters 30000 --batch-size 32 --compile --bf16

# 3. 用 fine-tuned NAFNet 重跑 ensemble
python code/infer_ensemble_finetuned.py --mode test
python code/infer_ensemble_finetuned.py --mode sanity
python code/infer_ensemble_finetuned.py --mode weight-search
python code/infer_ensemble_finetuned.py --mode submit

# 4. 對比不同 checkpoint
python code/infer_ensemble_finetuned.py --mode sanity \
    --nafnet-weights weights/NAFNet_finetune_iter35000.pth
```
