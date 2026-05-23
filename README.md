# SIDD Denoising Code Archive

All custom Python scripts for the VRDL Final Project (Topic 6: SIDD Benchmark - sRGB - PSNR).
This folder is a **read-only archive** of scripts originally developed in WSL at `/home/luluboy/projects/vrdl_final/code/`.

每一個phase都有對應的`phaseX.md`，裡面有更詳細的資訊，這裡是個總整理

## File Index

| File | Phase | Status | Purpose |
|---|---|---|---|
| `infer_baseline.py` | 1 | ✅ 40.3677 on Kaggle | NAFNet-w64 single-forward inference + CSV submission |
| `infer_tta.py` | 2 | ❌ 39.5528 (dead-end) | ×8 self-ensemble TTA; transforms correct, model just doesn't benefit. Has safety abort on negative delta |
| `infer_ensemble.py` | 3 | ✅ **40.5795 (current best)** | 3-model ensemble: NAFNet + Restormer + CGNet, weight-search support |
| `finetune_nafnet.py` | 4 | ❌ no improvement | NAFNet fine-tune on SIDD-Medium 320 pairs (overfit problem) |
| `infer_ensemble_finetuned.py` | 4 | ❌ 40.5583 | Same as Phase 3 but loads fine-tuned NAFNet |
| `infer_ensemble_v2.py` | 5 | ⏳ untested | Phase 3 + mirror padding + TLC sweep + EnsIR LSQ weighting |
| `verify_csv.py` | — | utility | Sanity-check submission CSV format |
| `test_*.py` | — | utility | Tiny scripts used to verify env (CUDA, basicsr, ckpt loading, .mat parsing) |
| `submissions_log.csv` | — | log | All submissions with timestamps + scores |

## Environment Setup (WSL Ubuntu 24.04)

```bash
# Python 3.12 venv
python3 -m venv ~/projects/vrdl_final/.venv
source ~/projects/vrdl_final/.venv/bin/activate

# PyTorch (Blackwell SM_120 needs cu128+)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Standard deps
pip install numpy scipy h5py einops timm opencv-python tqdm pandas scikit-image

# basicsr (NAFNet's framework). Note: requires --no-build-isolation to avoid sandbox re-pulling torch
pip install basicsr --no-build-isolation

# Patch the known torchvision.transforms.functional_tensor import error:
# In .venv/lib/python3.12/site-packages/basicsr/data/degradations.py line 8, change
#   from torchvision.transforms.functional_tensor import rgb_to_grayscale
# to
#   from torchvision.transforms.functional import rgb_to_grayscale
```

### Model Repos (needed for arch definitions)

```bash
cd ~/projects/vrdl_final/code
git clone https://github.com/megvii-research/NAFNet
git clone https://github.com/swz30/Restormer
git clone https://github.com/Ascend-Research/CascadedGaze
```

Symlink each repo's `basicsr/models/archs/*_arch.py` into `.venv/lib/python3.12/site-packages/basicsr/models/archs/` so the inference scripts can `from basicsr.models.archs.<name>_arch import <Class>`.

### Pretrained Weights

| File | Size | Source |
|---|---|---|
| `NAFNet-SIDD-width64.pth` | 464 MB | https://github.com/megvii-research/NAFNet/blob/main/docs/SIDD.md (Google Drive) |
| `Restormer_SIDD.pth` | 104 MB | https://huggingface.co/deepinv/Restormer/blob/main/real_denoising.pth |
| `CGNet_SIDD.pth` | 477 MB | https://github.com/Ascend-Research/CascadedGaze (Google Drive in README) |

## Data

| File | Size | Path | Purpose |
|---|---|---|---|
| `BenchmarkNoisyBlocksSrgb.mat` | 221 MB | data/ | Kaggle test set (no GT) |
| `ValidationNoisyBlocksSrgb.mat` | 219 MB | data/ | Local validation (noisy) |
| `ValidationGtBlocksSrgb.mat` | 221 MB | data/ | Local validation (GT) — for PSNR calc |
| `SIDD_Medium_Srgb.zip` | 12.3 GB | data/ | 160 scenes × 2 pairs = 320 (noisy, GT) PNG pairs for training |

All sourced from http://130.63.97.225/share/ (SIDD official mirror, undocumented).

## How to Run Each Phase

All commands assume `cd ~/projects/vrdl_final && source .venv/bin/activate` first.

### Phase 1 — Baseline (40.3677 on Kaggle)

```bash
python code/infer_baseline.py
```

Produces `submissions/SubmitSrgb_phase1_baseline.csv`. Runs in ~36s on RTX 5090.

### Phase 2 — ×8 TTA (DEAD-END, do not submit)

```bash
python code/infer_tta.py --mode test      # verify transform math
python code/infer_tta.py --mode sanity    # validate locally first (delta should be POSITIVE)
python code/infer_tta.py --mode submit    # auto-aborts on negative delta
```

Submitting Phase 2's output regressed Kaggle to 39.5528. The script aborts by default; use `--force-submit` only if you really want to test it again.

### Phase 3 — Multi-Model Ensemble (40.5795, current best)

```bash
python code/infer_ensemble.py --mode test           # verify 3 models load
python code/infer_ensemble.py --mode sanity         # baseline 1/3 ensemble val PSNR
python code/infer_ensemble.py --mode weight-search  # 66-combo simplex grid
python code/infer_ensemble.py --mode submit         # write phase3 CSV
```

### Phase 4 — Fine-tune NAFNet (no Kaggle improvement)

```bash
# Smoke test (no training, ~30s)
python code/finetune_nafnet.py --smoke-test

# Real training (~1-2 hours on RTX 5090 at bs=16, AMP-BF16, torch.compile)
python code/finetune_nafnet.py --iters 30000 --batch-size 32 --compile --bf16

# After training, ensemble with fine-tuned NAFNet
python code/infer_ensemble_finetuned.py --mode sanity
python code/infer_ensemble_finetuned.py --mode weight-search
python code/infer_ensemble_finetuned.py --mode submit
```

Beware: best.pth almost certainly comes from iter 1000 (essentially pretrained); later iters degrade due to overfitting on 320 pairs.

### Phase 5 v2 — Stacked Improvements (untested)

```bash
python code/infer_ensemble_v2.py --mode test
python code/infer_ensemble_v2.py --mode tlc-sweep      # find best TLC base_size per model
python code/infer_ensemble_v2.py --mode sanity
python code/infer_ensemble_v2.py --mode ensir-fit      # compute per-pixel weight LUT
python code/infer_ensemble_v2.py --mode weight-search  # fallback if EnsIR underperforms
python code/infer_ensemble_v2.py --mode submit
```

Includes: patch overlap mirror padding (256→320), TLC base_size sweep, EnsIR LSQ per-pixel weights. KBNet/MambaIR were planned but failed to integrate (see CLAUDE.md).

## Submission CSV Format

- Columns: `ID,BLOCK`
- 1281 lines (1 header + 1280 data rows)
- `ID`: `np.arange(1280)` as int64, contiguous 0..1279
- `BLOCK`: base64-encoded `.tobytes()` of `(256,256,3)` C-contiguous uint8 array
- Each BLOCK string is exactly 262144 characters
- Reference encoder: https://github.com/AbdoKamel/sidd_kaggle_submit/blob/main/prepare_submission_srgb.py

## Submission Log (from submissions_log.csv)

| Phase | Date | Val PSNR | Kaggle PSNR |
|---|---|---|---|
| phase1_baseline | 2026-05-19 | 41.072 | 40.3677 |
| phase2_tta8 | 2026-05-19 | 42.424* | 39.5528 |
| phase3_ensemble | 2026-05-19 | 40.254 | 40.5795 |
| phase4_ensemble_finetuned | 2026-05-20 | 40.255 | 40.5583 |

*Phase 2's val PSNR was inflated by a sampling bug (only image 0 sampled); the real stride-by-image val showed -0.35 dB delta.

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---|---|---|
| `torch.cuda.is_available() = False` | Wrong PyTorch wheel | Reinstall with `--index-url https://download.pytorch.org/whl/cu128` (Blackwell needs cu128+) |
| `basicsr` import error: `functional_tensor` | torchvision version mismatch | Patch `degradations.py` line 8 to use `torchvision.transforms.functional` |
| `pip install basicsr` hangs | PEP 517 isolated build re-downloads torch | Use `--no-build-isolation` |
| Model load: `missing/unexpected keys` | Wrong arch config | Read the YAML in the model's repo at `options/test/SIDD/*.yml` for correct constructor args |
| Restormer load fails | Wrong `LayerNorm_type` | SIDD config uses `BiasFree`, NOT `WithBias` |
| CSV submission rejected | Wrong byte order in BLOCK | Use Phase 1's CSV as reference; verify round-trip with `verify_csv.py` |
| `mamba-ssm` install fails | No prebuilt wheel for torch 2.11/cu128 | Either install CUDA toolkit + build from source, or skip MambaIR |
| Training overfit immediately | 320 pairs too small, 1750 epochs | Lower lr to 5e-6, fewer iters (5000), or just skip fine-tuning |

## Notes for Future Work

- All scripts default to `weights/NAFNet_finetune_best.pth` for fine-tuned NAFNet but accept `--nafnet-weights <path>` to override
- `--batch-size 64` works on RTX 5090 32 GB with `--bf16-heavy` for Restormer
- `torch.compile(mode='max-autotune')` has 2-3 min warmup but speeds up steady-state by 1.5-2×
- All accumulation operations should use float64, with single quantization step at the end (`clamp(0,1) * 255 → round → uint8`)
- Phase 6 (inference tricks) and Phase 7 (self-distillation) are noted but not implemented
