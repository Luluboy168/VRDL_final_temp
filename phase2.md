# Phase 2：×8 Self-Ensemble TTA（失敗：-0.81 dB）

> **目標**：對 Phase 1 加上幾何自集成（geometric self-ensemble），預期 +0.10-0.20 dB  
> **結果**：Kaggle PSNR **39.5528**（比 Phase 1 倒退 **-0.81 dB**） ❌  
> **檔案**：`infer_tta.py`

---

## 為什麼嘗試 TTA

Test-Time Augmentation 是計算機視覺的標準技巧。對於 image restoration：
- 同一張圖在不同方向（旋轉、翻轉）上推論，誤差會略有不同
- 平均多個 view 可以降低 variance，提升 PSNR
- NTIRE 賽事中常見 **+0.1-0.3 dB** 提升

## 核心概念：D4 對稱群

對一個 256×256 圖像，有 **8 個保持邊長不變的剛體變換**（dihedral group D4）：

| k (旋轉) | flip | 變換 |
|---|---|---|
| 0 | No  | identity |
| 0 | Yes | horizontal flip |
| 1 | No  | rotate 90° |
| 1 | Yes | rot 90° + h-flip |
| 2 | No  | rotate 180° |
| 2 | Yes | rot 180° + h-flip = v-flip |
| 3 | No  | rotate 270° |
| 3 | Yes | rot 270° + h-flip |

對每個變換：
1. 把 input apply 該變換 → 過模型 → 把 output **apply 反變換** → 加入累加器
2. 8 個 output 平均

## 實作細節

### 變換與反變換

```python
@torch.no_grad()
def self_ensemble_x8(model, x_uint8):
    x = x_uint8.float() / 255.0
    accum = torch.zeros_like(x, dtype=torch.float64)
    for k in range(4):
        for flip in (False, True):
            # forward transform
            t = torch.rot90(x, k, dims=(-2, -1))
            if flip:
                t = torch.flip(t, dims=(-1,))
            # model forward
            y = model(t)
            # inverse transform (反序!)
            if flip:
                y = torch.flip(y, dims=(-1,))  # flip 是 self-inverse
            y = torch.rot90(y, -k, dims=(-2, -1))  # rot90 反向轉 -k
            accum += y.double()
    avg = accum / 8.0
    return (avg.clamp_(0, 1) * 255.0).round().to(torch.uint8)
```

**關鍵細節**：
- **反變換順序要相反**：forward 是「先 rotate 後 flip」，inverse 必須「先 flip 後 rotate」
- **`rot90(y, -k)`**：負號才是反向（順時針 vs 逆時針）
- **float64 累加**：避免 8 次累加的 fp32 精度損失

### 數學一致性驗證

寫了 unit test 確保 8 個變換各自的 inverse pipeline 真的能還原 input（用 `torch.arange` 構造的合成 tensor，逐 pixel 比對）：

```python
def transform_self_inverse_test():
    x = torch.arange(256*256*3).reshape(1,3,256,256).float()
    for k in range(4):
        for flip in (False, True):
            t = forward_transform(x, k, flip)
            x_recovered = inverse_transform(t, k, flip)
            assert torch.allclose(x, x_recovered)
```

**unit test PASS** ✓ —— 變換數學完全正確。

## 為什麼還是失敗？

第一次跑 sanity 顯示 **+0.344 dB delta**（過度樂觀），上傳 Kaggle 拿到 **39.55**（暴跌）。

Debug 發現兩個 bug：

### Bug A：Sanity sample 偏誤

原本 sanity 取 32 個 validation blocks，但 inner loop 邏輯有 bug：

```python
# 錯誤版本
while count < 32:
    yield val_noisy[i_img, j_block]
    j_block += 1
    if j_block >= 32:
        j_block = 0
        i_img += 1  # ← 永遠不會執行，因為 count < 32 先觸發
```

→ 32 個 block 全部來自 **image 0**，而 image 0 剛好是少數 TTA 有幫助的場景。

修好後改成 **stride-by-image** sampling（10 images × 4 blocks），看到真實 delta = **-0.35 dB**。

### Bug B（真正原因）：NAFNet checkpoint 對旋轉敏感

把 D4 8 個變換各自 PSNR 列出來：

```
identity:        41.07
rot 180:         41.13
identity + flip: 40.85
rot 90 + flip:   40.55  ← 大幅變差
rot 270:         40.76
...
```

**90°、270° 旋轉的單獨 forward PSNR 比 identity 低 0.5 dB**，平均 8 個 view 把分數拉下來。

### 為什麼會這樣？

NAFNet 釋出的 checkpoint **訓練時沒做旋轉 augmentation**。SIDD 的智慧型手機照片有強烈的方向先驗（天空通常在上、文字通常水平），模型學到的 feature 對旋轉沒有 equivariance。每個旋轉版本的 forward 都有獨立誤差，平均反而稀釋了原始方向的強訊號。

### 排除其他可能性

| 假設 | 驗證 | 結論 |
|---|---|---|
| 變換數學錯了 | unit test PASS | ❌ |
| CSV 序列化錯 | 與 Phase 1 CSV byte-identical structure | ❌ |
| TLC 與旋轉衝突 | TLC kernel 384 ≥ 256 → 是 no-op | ❌ |
| AMP vs fp32 路徑差 | 只差 0.0003 dB | ❌ |
| **模型本身不從旋轉受益** | 7/10 images TTA 變差 | ✅ |

## 程式碼防呆

修好後加了安全機制：
- `--mode sanity` 用 stride-by-image 取 40 blocks（10 images × 4）
- `--mode submit` 自動先跑 sanity，**delta 負就 exit 3 拒絕寫 CSV**
- `--ensemble {x1,x2,x4_rot,x8}` 可選不同 TTA 強度
- 強制要 override：`--force-submit`（不建議）

## 如何執行

```bash
cd ~/projects/vrdl_final
source .venv/bin/activate

# 1. 確認變換數學正確
python code/infer_tta.py --mode test

# 2. 看本機 delta（這 checkpoint 上會看到負的）
python code/infer_tta.py --mode sanity

# 3. (不建議) 跑 submit 會自動 abort
python code/infer_tta.py --mode submit
```

## 學到的東西

1. **TTA 不是免費午餐**：需要模型本身對該變換有 equivariance 或學過該 augmentation
2. **驗證取樣要 stride-by-image**：random subset 容易踩到單一 image 的偏誤
3. **「正常的技巧」未必對特定 checkpoint 有效**：要先在 representative val 上驗證
4. **架構/訓練設定決定 TTA 是否有效**：transformer-based 模型（Restormer）對 TTA 比 NAFNet 友好
5. **寫安全機制很值得**：第二次提交都會 abort，省 Kaggle daily quota
