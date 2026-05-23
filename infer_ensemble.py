#!/usr/bin/env python3
"""Phase 3 inference: multi-model ensemble (NAFNet-w64 + Restormer + CGNet).

Ensembles three SIDD-trained denoisers with float64 accumulation:
  * NAFNet-width64 + TLC  (Phase 1 reference, ~40.37 dB on Kaggle)
  * Restormer (CVPR'22, ~40.02 dB SIDD sRGB paper)
  * CascadedGaze / CGNet (TMLR'24, ~40.39 dB SIDD sRGB paper) + TLC

All three models are loaded simultaneously on cuda:0 (32 GB on a 5090 has
plenty of headroom: each model is <500 MB, three together ~1.5 GB plus
activations). Inputs are batched (default 32 blocks per forward) and the
whole benchmark .mat is pre-loaded as a single uint8 tensor on the GPU so
that batches are sliced with zero host->device transfer overhead per step.

Float64 accumulation, fp32 model forwards (no AMP), final clamp/round/quant
happens *once* at the end of each batch.

Modes
-----
  --mode test
      Forward a dummy 32x3x256x256 batch through each model and print
      per-model VRAM usage. Verifies that all three checkpoints load and
      run without error. No CSV is written.

  --mode sanity
      Stride-by-image val sample (default 10 images x 4 blocks = 40 blocks).
      Reports per-model 40-block PSNR plus the uniform-1/3 ensemble PSNR and
      delta vs best single. Uses the same stride-by-image sampler as Phase 2
      so the result is representative across scenes.

  --mode weight-search
      Same 40-block val sample. Caches each model's float32 outputs once
      (no re-forwards), then grid-searches the simplex (alpha+beta+gamma=1,
      step 0.1) on the fly. Prints top-5 weight combos and writes the best
      (alpha, beta, gamma) to weights/ensemble_weights.json.

  --mode submit
      Loads weights from ensemble_weights.json (or uniform 1/3 if absent).
      Runs the stride-by-image sanity first; if ensemble PSNR is worse than
      the best single-model PSNR on the val sample, ABORTS with exit code 3.
      Otherwise writes submissions/SubmitSrgb_phase3_ensemble.csv plus a
      log.csv row and a phase3_runtime.txt entry.
"""
import os
import sys
import time
import base64
import datetime
import argparse
import json
from pathlib import Path

PROJECT = Path('/home/luluboy/projects/vrdl_final').resolve()
NAFNET_REPO = PROJECT / 'code' / 'NAFNet'
RESTORMER_REPO = PROJECT / 'code' / 'Restormer'
CGNET_REPO = PROJECT / 'code' / 'CascadedGaze'

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from tqdm import tqdm
import pandas as pd


# -----------------------------------------------------------------------------
# Arch module setup: NAFNet's archs are already installed into the venv's
# basicsr/models/archs/. We do the same for Restormer and CGNet by symlinking
# their arch files in. This means `from basicsr.models.archs.X_arch import Y`
# Just Works without any sys.path or importlib hackery -- the same pattern
# Phase 1 and Phase 2 already rely on.
#
# All three repos use the SAME arch_util.py (LayerNorm2d / LayerNormFunction
# are identical across NAFNet and CGNet; Restormer's restormer_arch.py has no
# basicsr deps at all). So the venv's existing NAFNet arch_util is fine for
# everyone.
# -----------------------------------------------------------------------------
def _ensure_arch_installed():
    """Symlink restormer_arch.py and CGNet_arch.py into the venv's
    basicsr/models/archs/ directory if they aren't already there. Idempotent.
    Returns the path it operated on (for logging)."""
    # Find the venv's basicsr archs dir. We search sys.path for an installed
    # basicsr that already contains NAFNet_arch.py (the marker that this is
    # the patched venv install, not a sibling repo's basicsr/).
    candidates = []
    for p in sys.path:
        p = Path(p)
        cand = p / 'basicsr' / 'models' / 'archs'
        if (cand / 'NAFNet_arch.py').exists() and (cand / '__init__.py').exists():
            candidates.append(cand)
    if not candidates:
        raise RuntimeError(
            'Could not find the venv basicsr/models/archs/ directory with '
            'NAFNet_arch.py. Has the NAFNet symlink step been done?')
    archs_dir = candidates[0]

    to_link = [
        (RESTORMER_REPO / 'basicsr' / 'models' / 'archs' / 'restormer_arch.py',
         archs_dir / 'restormer_arch.py'),
        (CGNET_REPO / 'basicsr' / 'models' / 'archs' / 'CGNet_arch.py',
         archs_dir / 'CGNet_arch.py'),
    ]
    for src, dst in to_link:
        if not src.exists():
            raise FileNotFoundError(f'Expected source arch file missing: {src}')
        if dst.exists() or dst.is_symlink():
            # Already in place; make sure it points at our expected source.
            continue
        try:
            dst.symlink_to(src)
            print(f'[arch-install] Symlinked {dst} -> {src}', flush=True)
        except OSError as e:
            # Fallback to copy if symlinks are unavailable for some reason
            import shutil
            shutil.copy2(src, dst)
            print(f'[arch-install] Symlink failed ({e}), copied {src} -> {dst}',
                  flush=True)
    return archs_dir


# -----------------------------------------------------------------------------
# Model construction helpers. We build each model behind a temporary_syspath
# block so its arch imports resolve to the model's own repo.
# -----------------------------------------------------------------------------
def _load_state(model, ckpt_path, name):
    """Generic checkpoint loader: tries params_ema, params, state_dict, model.
    Strips a 'module.' prefix if the checkpoint was DataParallel-saved.
    """
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = None
    used_key = None
    if isinstance(ckpt, dict):
        for key in ['params_ema', 'params', 'state_dict', 'model']:
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                used_key = key
                break
    if state is None:
        state = ckpt
        used_key = 'raw_state_dict'
    state = {k.replace('module.', ''): v for k, v in state.items()}
    res = model.load_state_dict(state, strict=True)
    print(f'[{name}] load_state_dict OK (key={used_key}, missing={len(res.missing_keys)}, '
          f'unexpected={len(res.unexpected_keys)})', flush=True)


def build_nafnet(weights_path):
    """NAFNet-width64 + TLC (Phase 1 reference)."""
    print('[nafnet] Building NAFNet-width64 + TLC ...', flush=True)
    from basicsr.models.archs.NAFNet_arch import NAFNet
    from basicsr.models.archs.local_arch import Local_Base

    class NAFNetLocal(Local_Base, NAFNet):
        def __init__(self, *args, train_size=(1, 3, 256, 256), fast_imp=False, **kwargs):
            Local_Base.__init__(self)
            NAFNet.__init__(self, *args, **kwargs)
            N, C, H, W = train_size
            base_size = (int(H * 1.5), int(W * 1.5))
            self.eval()
            self.convert(base_size=base_size, train_size=train_size, fast_imp=fast_imp)

    model = NAFNetLocal(
        img_channel=3, width=64,
        enc_blk_nums=[2, 2, 4, 8],
        middle_blk_num=12,
        dec_blk_nums=[2, 2, 2, 2],
        train_size=(1, 3, 256, 256),
        fast_imp=False,
    )
    _load_state(model, weights_path, 'nafnet')
    model.eval()
    return model


def build_restormer(weights_path):
    """Restormer real-denoising config (CVPR'22, SIDD)."""
    print('[restormer] Building Restormer (real denoising) ...', flush=True)
    from basicsr.models.archs.restormer_arch import Restormer
    model = Restormer(
        inp_channels=3, out_channels=3,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type='BiasFree',   # SIDD config (RealDenoising_Restormer.yml)
        dual_pixel_task=False,
    )
    _load_state(model, weights_path, 'restormer')
    model.eval()
    return model


def build_cgnet(weights_path):
    """CascadedGaze (CGNet, TMLR'24) + TLC wrapper.

    CGNet is built on top of the NAFNet codebase so it has a Local_Base
    available too; we wrap with TLC the same way for parity with NAFNet.
    """
    print('[cgnet] Building CGNet (CascadedGaze) + TLC ...', flush=True)
    from basicsr.models.archs.CGNet_arch import CascadedGaze
    from basicsr.models.archs.local_arch import Local_Base

    class CascadedGazeLocal(Local_Base, CascadedGaze):
        def __init__(self, *args, train_size=(1, 3, 256, 256), fast_imp=False, **kwargs):
            Local_Base.__init__(self)
            CascadedGaze.__init__(self, *args, **kwargs)
            N, C, H, W = train_size
            base_size = (int(H * 1.5), int(W * 1.5))
            self.eval()
            with torch.no_grad():
                self.convert(base_size=base_size, train_size=train_size, fast_imp=fast_imp)

    # CascadedGaze-SIDD config (options/test/SIDD/CascadedGaze-SIDD.yml)
    model = CascadedGazeLocal(
        img_channel=3,
        width=60,
        enc_blk_nums=[2, 2, 4, 6],
        middle_blk_num=10,
        dec_blk_nums=[2, 2, 2, 2],
        GCE_CONVS_nums=[3, 3, 2, 2],
        train_size=(1, 3, 256, 256),
        fast_imp=False,
    )
    _load_state(model, weights_path, 'cgnet')
    model.eval()
    return model


# -----------------------------------------------------------------------------
# Ensemble forward
# -----------------------------------------------------------------------------
@torch.no_grad()
def ensemble_forward(models, weights, batch_uint8):
    """Run all models on a uint8 batch and weight-average outputs in float64.

    Args:
        models: list of (name, nn.Module). Each module accepts a [B,3,H,W]
            fp32 tensor in [0,1] and returns same.
        weights: list of floats (one per model). Normalized internally.
        batch_uint8: [B,3,H,W] uint8 tensor on CUDA.
    Returns:
        [B,3,H,W] uint8 tensor on CUDA (clamped + rounded).
    """
    x = batch_uint8.float().div_(255.0)
    accum = torch.zeros_like(x, dtype=torch.float64)
    total_w = 0.0
    for (name, m), w in zip(models, weights):
        if w == 0.0:
            continue
        y = m(x).float()
        accum.add_(y.double(), alpha=float(w))
        total_w += float(w)
    accum.div_(total_w)
    accum.clamp_(0.0, 1.0).mul_(255.0).round_()
    return accum.to(torch.uint8)


@torch.no_grad()
def single_forward(model, batch_uint8):
    """Per-model forward (no AMP, fp32, then clamp/round/quant to uint8).

    Returns BOTH the uint8 result (for PSNR) and the fp32 [0,1] result
    (for caching in --mode weight-search to avoid re-forwards).
    """
    x = batch_uint8.float().div_(255.0)
    y = model(x).float()
    y_clipped = y.clamp(0.0, 1.0)            # fp32 [0,1] for caching
    out_u8 = y_clipped.mul(255.0).round().to(torch.uint8)
    return out_u8, y_clipped


# -----------------------------------------------------------------------------
# Data loading helpers
# -----------------------------------------------------------------------------
def load_mat_to_cuda(path, key, device='cuda'):
    """Load a .mat blocks file (N_img, N_blk, H, W, 3) uint8 and move to GPU."""
    arr = sio.loadmat(path)[key]
    assert arr.dtype == np.uint8, f'{path} dtype is {arr.dtype}, expected uint8'
    # Keep as torch uint8 on CPU+pinned for a quick host->device copy.
    t = torch.from_numpy(arr)
    if device.startswith('cuda'):
        t = t.to(device, non_blocking=True)
    return t  # shape (N_img, N_blk, H, W, 3) uint8


def blocks_to_nchw(blocks_uint8):
    """(B,H,W,3) uint8 -> (B,3,H,W) uint8 contiguous."""
    return blocks_uint8.permute(0, 3, 1, 2).contiguous()


def compute_psnr_uint8(a, b):
    """PSNR on uint8 RGB arrays (max=255)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse <= 0:
        return float('inf')
    return 10.0 * np.log10((255.0 ** 2) / mse)


def stride_by_image_indices(n_images, blocks_per_image, total_images=40, total_per_image=32):
    """Stride-by-image sampler from Phase 2. n_images, blocks_per_image clamped."""
    n_images = min(n_images, total_images)
    blocks_per_image = min(blocks_per_image, total_per_image)
    for r in range(blocks_per_image):
        for i in range(n_images):
            yield (i, r)


def gather_sanity_blocks(val_noisy_gpu, val_gt_gpu, n_images, blocks_per_image):
    """Build a (B,3,256,256) uint8 GPU batch from stride-by-image sampling.
    Returns (noisy_batch, gt_batch, idx_list) all on GPU as uint8.
    """
    idxs = list(stride_by_image_indices(n_images, blocks_per_image))
    # Index into (40,32,256,256,3) uint8 tensor
    i_idx = torch.tensor([i for (i, j) in idxs], dtype=torch.long, device=val_noisy_gpu.device)
    j_idx = torch.tensor([j for (i, j) in idxs], dtype=torch.long, device=val_noisy_gpu.device)
    noisy = val_noisy_gpu[i_idx, j_idx]  # (B,256,256,3)
    gt = val_gt_gpu[i_idx, j_idx]
    return blocks_to_nchw(noisy), blocks_to_nchw(gt), idxs


# -----------------------------------------------------------------------------
# CLI args
# -----------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['test', 'sanity', 'weight-search', 'submit'],
                   default='sanity')
    p.add_argument('--batch-size', type=int, default=32,
                   help='Block batch size per ensemble forward (default 32). '
                        'A 5090 with 32 GB should handle 64 easily.')
    p.add_argument('--nafnet-weights', default=str(PROJECT / 'weights' / 'NAFNet-SIDD-width64.pth'))
    p.add_argument('--restormer-weights', default=str(PROJECT / 'weights' / 'Restormer_SIDD.pth'))
    p.add_argument('--cgnet-weights', default=str(PROJECT / 'weights' / 'CGNet_SIDD.pth'))
    p.add_argument('--benchmark', default=str(PROJECT / 'data' / 'BenchmarkNoisyBlocksSrgb.mat'))
    p.add_argument('--val-noisy', default=str(PROJECT / 'data' / 'ValidationNoisyBlocksSrgb.mat'))
    p.add_argument('--val-gt', default=str(PROJECT / 'data' / 'ValidationGtBlocksSrgb.mat'))
    p.add_argument('--out-csv', default=str(PROJECT / 'submissions' / 'SubmitSrgb_phase3_ensemble.csv'))
    p.add_argument('--log-csv', default=str(PROJECT / 'submissions' / 'log.csv'))
    p.add_argument('--runtime-log', default=str(PROJECT / 'logs' / 'phase3_runtime.txt'))
    p.add_argument('--weights-json', default=str(PROJECT / 'weights' / 'ensemble_weights.json'),
                   help='Path to JSON with {"weights": [alpha, beta, gamma]} '
                        'for submit mode. Default to uniform if missing.')
    p.add_argument('--sanity-images', type=int, default=10)
    p.add_argument('--sanity-blocks-per-image', type=int, default=4)
    p.add_argument('--grid-step', type=float, default=0.1,
                   help='Simplex grid step for weight-search (default 0.1 -> 66 combos).')
    p.add_argument('--force-submit', action='store_true',
                   help='Allow --mode submit even when ensemble underperforms best single.')
    p.add_argument('--compile', action='store_true',
                   help='torch.compile each model (slow first call, faster steady-state). '
                        'Off by default because per-batch shapes are static and the eager '
                        'path is already ~3 ms/block on a 5090.')
    return p.parse_args()


# -----------------------------------------------------------------------------
# Build all models
# -----------------------------------------------------------------------------
def build_all(args, do_compile=False):
    """Return list of (name, model.cuda().eval()). Order: NAFNet, Restormer, CGNet."""
    models = []
    t0 = time.time()
    nafnet = build_nafnet(args.nafnet_weights).cuda()
    if torch.cuda.is_available():
        vram_n = torch.cuda.memory_allocated() / 1e9
        print(f'[vram] after NAFNet: {vram_n:.2f} GB allocated', flush=True)
    models.append(('nafnet', nafnet))

    restormer = build_restormer(args.restormer_weights).cuda()
    if torch.cuda.is_available():
        vram_r = torch.cuda.memory_allocated() / 1e9
        print(f'[vram] after Restormer: {vram_r:.2f} GB allocated', flush=True)
    models.append(('restormer', restormer))

    cgnet = build_cgnet(args.cgnet_weights).cuda()
    if torch.cuda.is_available():
        vram_c = torch.cuda.memory_allocated() / 1e9
        print(f'[vram] after CGNet: {vram_c:.2f} GB allocated', flush=True)
    models.append(('cgnet', cgnet))
    print(f'[build] All 3 models built+loaded+moved to CUDA in {time.time()-t0:.1f} s', flush=True)

    if do_compile:
        for i, (name, m) in enumerate(models):
            print(f'[compile] torch.compile({name}, mode=max-autotune) ...', flush=True)
            try:
                models[i] = (name, torch.compile(m, mode='max-autotune'))
            except Exception as e:
                print(f'[compile] {name}: torch.compile FAILED ({type(e).__name__}: {e}). '
                      f'Falling back to eager.', flush=True)
    return models


# -----------------------------------------------------------------------------
# Mode: test (smoke)
# -----------------------------------------------------------------------------
def run_test_mode(args):
    """Build all 3 models, run a dummy 32x3x256x256 batch through each."""
    print('[test] Smoke test: build all 3 models + forward dummy batch ...', flush=True)
    models = build_all(args, do_compile=False)

    B = args.batch_size
    H = W = 256
    print(f'[test] Generating dummy uint8 batch of shape ({B},3,{H},{W}) on cuda ...', flush=True)
    torch.manual_seed(0)
    dummy = torch.randint(0, 256, (B, 3, H, W), dtype=torch.uint8, device='cuda')

    for name, m in models:
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            x = dummy.float().div_(255.0)
            y = m(x)
        torch.cuda.synchronize()
        dt = time.time() - t0
        mem = torch.cuda.memory_allocated() / 1e9
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f'[test] {name:10s}: forward OK, out_shape={tuple(y.shape)} '
              f'dtype={y.dtype} elapsed={dt*1000:.0f} ms '
              f'alloc={mem:.2f} GB peak={peak:.2f} GB', flush=True)

    # Now do the ensemble forward
    print('[test] Running ensemble forward (uniform 1/3 weights) ...', flush=True)
    torch.cuda.synchronize()
    t0 = time.time()
    out = ensemble_forward(models, [1/3, 1/3, 1/3], dummy)
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f'[test] ensemble  : forward OK, out_shape={tuple(out.shape)} '
          f'dtype={out.dtype} elapsed={dt*1000:.0f} ms peak_alloc={peak:.2f} GB', flush=True)
    print('[test] PASS', flush=True)


# -----------------------------------------------------------------------------
# Mode: sanity (stride-by-image val PSNR for each single model + ensemble)
# -----------------------------------------------------------------------------
def _gpu_uint8_to_numpy(t):
    """(B,3,H,W) uint8 cuda -> (B,H,W,3) uint8 numpy on CPU."""
    return t.permute(0, 2, 3, 1).contiguous().cpu().numpy()


def per_model_val_psnrs(models, val_noisy_gpu, val_gt_gpu, n_images, bpi, batch_size):
    """Run each model + the uniform-1/3 ensemble on the stride-by-image sample.

    Returns dict {model_name: float_psnr, 'ensemble_uniform': float_psnr,
                  'noisy': float_psnr, 'idxs': [...]}
    Also returns the fp32 per-block per-model outputs (in [0,1]) on CPU so
    that weight-search can re-mix them without re-running forwards.
    """
    noisy_nchw, gt_nchw, idxs = gather_sanity_blocks(val_noisy_gpu, val_gt_gpu, n_images, bpi)
    B = noisy_nchw.shape[0]
    gt_np = _gpu_uint8_to_numpy(gt_nchw)
    noisy_np = _gpu_uint8_to_numpy(noisy_nchw)

    # noisy baseline (per-block PSNR averaged)
    noisy_psnrs = np.array(
        [compute_psnr_uint8(noisy_np[k], gt_np[k]) for k in range(B)], dtype=np.float64)

    # We process batches; for each batch we want both
    #   - uint8 clamp/round output for PSNR per model
    #   - cached fp32 [0,1] output for weight-search re-mixing
    per_model_uint8 = {name: torch.empty_like(noisy_nchw) for (name, _) in models}
    # Cache fp32 outputs on CPU as float16 to keep memory small (40 blocks ~ 7.5 MB).
    # We need fp32 precision for accurate float64 mixing, so keep float32.
    per_model_fp32 = {name: torch.empty((B, 3, 256, 256), dtype=torch.float32) for (name, _) in models}

    print(f'[sanity] Running {B} blocks through each model (batch_size={batch_size}) ...', flush=True)
    for start in tqdm(range(0, B, batch_size), desc='[sanity]', mininterval=1.0):
        end = min(start + batch_size, B)
        sub = noisy_nchw[start:end]
        for name, m in models:
            out_u8, out_fp32 = single_forward(m, sub)
            per_model_uint8[name][start:end] = out_u8
            per_model_fp32[name][start:end] = out_fp32.cpu()

    psnrs = {'noisy': float(noisy_psnrs.mean()), 'idxs': idxs}
    for name, _ in models:
        np_arr = _gpu_uint8_to_numpy(per_model_uint8[name])
        psnrs[name] = float(np.mean(
            [compute_psnr_uint8(np_arr[k], gt_np[k]) for k in range(B)]))

    # Uniform 1/3 ensemble PSNR (computed directly from cached fp32 outputs)
    accum = torch.zeros((B, 3, 256, 256), dtype=torch.float64)
    n = len(models)
    for name, _ in models:
        accum.add_(per_model_fp32[name].double(), alpha=1.0 / n)
    accum.clamp_(0.0, 1.0).mul_(255.0).round_()
    ens_u8 = accum.to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()
    psnrs['ensemble_uniform'] = float(np.mean(
        [compute_psnr_uint8(ens_u8[k], gt_np[k]) for k in range(B)]))

    return psnrs, per_model_fp32, gt_np


def run_sanity_mode(args):
    models = build_all(args, do_compile=args.compile)

    print('[sanity] Loading validation .mat files onto GPU ...', flush=True)
    val_noisy = load_mat_to_cuda(args.val_noisy, 'ValidationNoisyBlocksSrgb')
    val_gt = load_mat_to_cuda(args.val_gt, 'ValidationGtBlocksSrgb')
    assert val_noisy.shape == val_gt.shape == (40, 32, 256, 256, 3)

    psnrs, per_model_fp32, gt_np = per_model_val_psnrs(
        models, val_noisy, val_gt,
        args.sanity_images, args.sanity_blocks_per_image, args.batch_size)

    n = len(psnrs['idxs'])
    print('', flush=True)
    print(f'Noisy baseline                  {n}-block val PSNR: {psnrs["noisy"]:.3f} dB', flush=True)
    print(f'Single-forward NAFNet           {n}-block val PSNR: {psnrs["nafnet"]:.3f} dB', flush=True)
    print(f'Single-forward Restormer        {n}-block val PSNR: {psnrs["restormer"]:.3f} dB', flush=True)
    print(f'Single-forward CGNet            {n}-block val PSNR: {psnrs["cgnet"]:.3f} dB', flush=True)
    print(f'Ensemble (uniform 1/3 each)     {n}-block val PSNR: {psnrs["ensemble_uniform"]:.3f} dB', flush=True)

    best_single = max(psnrs['nafnet'], psnrs['restormer'], psnrs['cgnet'])
    best_name = max(['nafnet', 'restormer', 'cgnet'], key=lambda k: psnrs[k])
    delta = psnrs['ensemble_uniform'] - best_single
    print(f'Best single model: {best_name} @ {best_single:.3f} dB', flush=True)
    print(f'Ensemble delta vs best single:                     {delta:+.3f} dB', flush=True)

    if delta < 0:
        print(f'[sanity] WARNING: ensemble delta is NEGATIVE. Run --mode weight-search '
              f'before --mode submit.', flush=True)
    elif delta < 0.05:
        print(f'[sanity] WARN: ensemble delta is < 0.05 dB. Borderline. '
              f'Run --mode weight-search to try non-uniform weights.', flush=True)
    else:
        print(f'[sanity] OK: ensemble delta is positive. Safe to submit with uniform '
              f'weights, or run --mode weight-search to squeeze a few more mdB.',
              flush=True)
    return psnrs, per_model_fp32, gt_np


# -----------------------------------------------------------------------------
# Mode: weight-search (simplex grid)
# -----------------------------------------------------------------------------
def simplex_grid(step):
    """Yield (a, b, c) with a+b+c == 1 on a step-spaced grid. step like 0.1.

    Includes the corners (1,0,0) etc so single-model baselines are evaluated
    too. Step 0.1 -> 66 combos. Step 0.05 -> 231 combos. Step 0.02 -> 1326.
    """
    n = int(round(1.0 / step))
    # tolerance for the sum check (floating-point step)
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            a, b, c = i / n, j / n, k / n
            yield (a, b, c)


def run_weight_search(args):
    """Cache per-model fp32 outputs once, then sweep weights on simplex."""
    psnrs, per_model_fp32, gt_np = run_sanity_mode(args)
    print('', flush=True)
    print('[weight-search] Searching simplex grid for best (alpha, beta, gamma) ...',
          flush=True)
    B = per_model_fp32['nafnet'].shape[0]
    # Cast to float32 on GPU once for fast mixing.
    if torch.cuda.is_available():
        cache = {k: per_model_fp32[k].cuda(non_blocking=True) for k in per_model_fp32}
    else:
        cache = per_model_fp32
    names = ['nafnet', 'restormer', 'cgnet']
    gt_np_arr = gt_np

    results = []
    grid = list(simplex_grid(args.grid_step))
    pbar = tqdm(total=len(grid), desc='[grid]', mininterval=1.0)
    for (a, b, c) in grid:
        weights = {'nafnet': a, 'restormer': b, 'cgnet': c}
        accum = torch.zeros((B, 3, 256, 256), dtype=torch.float64,
                             device=cache['nafnet'].device)
        total_w = 0.0
        for nm in names:
            w = weights[nm]
            if w == 0.0:
                continue
            accum.add_(cache[nm].double(), alpha=float(w))
            total_w += float(w)
        if total_w <= 0.0:
            pbar.update(1); continue
        accum.div_(total_w)
        accum.clamp_(0.0, 1.0).mul_(255.0).round_()
        u8 = accum.to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
        psnr_val = float(np.mean([compute_psnr_uint8(u8[k], gt_np_arr[k]) for k in range(B)]))
        results.append({'weights': (a, b, c), 'psnr': psnr_val})
        pbar.update(1)
    pbar.close()

    results.sort(key=lambda r: r['psnr'], reverse=True)
    print('', flush=True)
    print(f'[weight-search] Top 10 weight combos (nafnet, restormer, cgnet):', flush=True)
    for i, r in enumerate(results[:10]):
        a, b, c = r['weights']
        marker = '  *' if i == 0 else '   '
        print(f'  {marker} ({a:.2f}, {b:.2f}, {c:.2f}) -> {r["psnr"]:.4f} dB',
              flush=True)

    best = results[0]
    # Compare to corners for context
    corner_psnrs = {}
    for r in results:
        if r['weights'] in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]:
            corner_psnrs[r['weights']] = r['psnr']
    print('', flush=True)
    print(f'[weight-search] Single-model PSNRs (from grid corners):', flush=True)
    if (1.0, 0.0, 0.0) in corner_psnrs:
        print(f'  NAFNet alone   : {corner_psnrs[(1.0, 0.0, 0.0)]:.4f} dB', flush=True)
    if (0.0, 1.0, 0.0) in corner_psnrs:
        print(f'  Restormer alone: {corner_psnrs[(0.0, 1.0, 0.0)]:.4f} dB', flush=True)
    if (0.0, 0.0, 1.0) in corner_psnrs:
        print(f'  CGNet alone    : {corner_psnrs[(0.0, 0.0, 1.0)]:.4f} dB', flush=True)
    print(f'  Best mix       : ({best["weights"][0]:.2f}, {best["weights"][1]:.2f}, '
          f'{best["weights"][2]:.2f}) -> {best["psnr"]:.4f} dB', flush=True)

    out_json = args.weights_json
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'weights': list(best['weights']),
        'order': ['nafnet', 'restormer', 'cgnet'],
        'val_psnr': best['psnr'],
        'grid_step': args.grid_step,
        'n_blocks': B,
        'timestamp_utc': datetime.datetime.utcnow().isoformat() + 'Z',
    }
    with open(out_json, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'[weight-search] Saved best weights to {out_json}', flush=True)
    return best


# -----------------------------------------------------------------------------
# Mode: submit (full benchmark inference)
# -----------------------------------------------------------------------------
def run_submit_mode(args):
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.runtime_log).parent.mkdir(parents=True, exist_ok=True)

    # Resolve ensemble weights.
    if os.path.exists(args.weights_json):
        with open(args.weights_json, 'r') as f:
            cfg = json.load(f)
        weights = [float(w) for w in cfg['weights']]
        order = cfg.get('order', ['nafnet', 'restormer', 'cgnet'])
        print(f'[submit] Loaded weights from {args.weights_json}: '
              f'{dict(zip(order, weights))}', flush=True)
    else:
        weights = [1/3, 1/3, 1/3]
        order = ['nafnet', 'restormer', 'cgnet']
        print(f'[submit] No weights JSON at {args.weights_json}; using uniform 1/3.',
              flush=True)
    assert order == ['nafnet', 'restormer', 'cgnet'], \
        f'Weights JSON model order must be [nafnet, restormer, cgnet], got {order}'

    # ---- sanity gate -----------------------------------------------------
    psnrs, per_model_fp32, gt_np = run_sanity_mode(args)

    # Compute the *configured* (non-uniform) ensemble's PSNR on the same sample.
    B = per_model_fp32['nafnet'].shape[0]
    accum = torch.zeros((B, 3, 256, 256), dtype=torch.float64)
    total_w = 0.0
    for name, w in zip(order, weights):
        if w == 0.0: continue
        accum.add_(per_model_fp32[name].double(), alpha=float(w))
        total_w += float(w)
    accum.div_(total_w)
    accum.clamp_(0.0, 1.0).mul_(255.0).round_()
    cfg_u8 = accum.to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()
    cfg_psnr = float(np.mean([compute_psnr_uint8(cfg_u8[k], gt_np[k]) for k in range(B)]))
    best_single = max(psnrs['nafnet'], psnrs['restormer'], psnrs['cgnet'])
    best_name = max(['nafnet', 'restormer', 'cgnet'], key=lambda k: psnrs[k])
    delta = cfg_psnr - best_single
    print('', flush=True)
    print(f'[submit] Configured-ensemble PSNR ({tuple(round(w,3) for w in weights)}): '
          f'{cfg_psnr:.4f} dB', flush=True)
    print(f'[submit] Best single ({best_name}): {best_single:.4f} dB', flush=True)
    print(f'[submit] Delta (cfg ens - best single): {delta:+.4f} dB', flush=True)

    if delta < 0 and not args.force_submit:
        print(f'[submit] ABORT: ensemble delta {delta:+.4f} dB is NEGATIVE on the '
              f'stride-by-image val sample. Submitting would likely *worsen* the '
              f'Kaggle score. Run --mode weight-search to find better weights, '
              f'or override with --force-submit.', flush=True)
        sys.exit(3)

    # ---- full benchmark --------------------------------------------------
    # Re-grab the model handles. Build a fresh set so they aren't holding
    # any sanity-stage tensors.
    print('[submit] Re-building models for benchmark inference ...', flush=True)
    # Drop sanity-stage references to free VRAM
    del per_model_fp32
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    models = build_all(args, do_compile=args.compile)

    print(f'[bench] Loading benchmark .mat onto GPU ...', flush=True)
    bench = load_mat_to_cuda(args.benchmark, 'BenchmarkNoisyBlocksSrgb')
    assert bench.shape == (40, 32, 256, 256, 3)
    # Flatten image+block dims so we batch contiguously.
    bench_flat = bench.reshape(-1, 256, 256, 3)  # (1280, 256, 256, 3)
    n_total = bench_flat.shape[0]
    bench_nchw = blocks_to_nchw(bench_flat)      # (1280, 3, 256, 256) uint8

    out_blocks_u8 = torch.empty_like(bench_nchw, device='cuda')
    t0 = time.time()
    pbar = tqdm(total=n_total, desc=f'[bench bs={args.batch_size}]', mininterval=1.0)
    for start in range(0, n_total, args.batch_size):
        end = min(start + args.batch_size, n_total)
        sub = bench_nchw[start:end]
        out_blocks_u8[start:end] = ensemble_forward(models, weights, sub)
        pbar.update(end - start)
    pbar.close()
    elapsed = time.time() - t0
    print(f'[bench] Done. {n_total} blocks in {elapsed:.1f} s '
          f'({elapsed/n_total*1000:.1f} ms/block)', flush=True)
    assert n_total == 1280

    # uint8 (B,3,256,256) -> (B,256,256,3) C-contiguous for base64 encoding
    out_hwc = out_blocks_u8.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    assert out_hwc.shape == (1280, 256, 256, 3) and out_hwc.dtype == np.uint8
    output_blocks_b64 = [base64.b64encode(out_hwc[k].tobytes()).decode('utf-8')
                         for k in range(n_total)]

    # CSV identical to Phase 1
    df = pd.DataFrame()
    df['ID'] = np.arange(n_total)
    df['BLOCK'] = output_blocks_b64
    df.to_csv(args.out_csv, index=False)
    out_size = os.path.getsize(args.out_csv)
    print(f'[submit] Wrote {args.out_csv} ({out_size/1e6:.1f} MB)', flush=True)

    # Runtime log
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    with open(args.runtime_log, 'w') as f:
        f.write(f'phase3_ensemble NAFNet-w64+TLC + Restormer + CGNet+TLC\n')
        f.write(f'timestamp_utc: {datetime.datetime.utcnow().isoformat()}Z\n')
        f.write(f'device: {device_name}\n')
        f.write(f'torch: {torch.__version__}\n')
        f.write(f'weights: {dict(zip(order, [round(w,4) for w in weights]))}\n')
        f.write(f'batch_size: {args.batch_size}\n')
        f.write(f'val_sanity_psnr_per_model:\n')
        for k in ['nafnet', 'restormer', 'cgnet', 'ensemble_uniform']:
            f.write(f'  {k}: {psnrs[k]:.4f}\n')
        f.write(f'val_configured_ensemble_psnr: {cfg_psnr:.4f}\n')
        f.write(f'val_delta_vs_best_single: {delta:+.4f}\n')
        f.write(f'benchmark_elapsed_sec: {elapsed:.2f}\n')
        f.write(f'blocks_per_sec: {n_total/elapsed:.2f}\n')
        f.write(f'out_csv: {args.out_csv}\n')
        f.write(f'out_csv_bytes: {out_size}\n')
    print(f'[log] Wrote runtime log to {args.runtime_log}', flush=True)

    # log.csv append. Use empirical val->Kaggle gap of -0.70 dB.
    expected_kaggle = cfg_psnr - 0.70
    cfg_str = ('NAFNet-w64+TLC + Restormer + CGNet+TLC, '
               f'weights=({weights[0]:.2f},{weights[1]:.2f},{weights[2]:.2f}), '
               f'bs={args.batch_size}')
    log_row = {
        'timestamp': datetime.datetime.utcnow().isoformat() + 'Z',
        'phase': 'phase3_ensemble',
        'config': cfg_str,
        'val_psnr': cfg_psnr,
        'expected_kaggle_psnr': expected_kaggle,
        'csv_path': args.out_csv,
    }
    log_cols = ['timestamp', 'phase', 'config', 'val_psnr', 'expected_kaggle_psnr', 'csv_path']
    if os.path.exists(args.log_csv):
        log_df = pd.read_csv(args.log_csv)
        log_df = pd.concat([log_df, pd.DataFrame([log_row])], ignore_index=True)
    else:
        log_df = pd.DataFrame([log_row], columns=log_cols)
    log_df.to_csv(args.log_csv, index=False)
    print(f'[log] Appended to {args.log_csv} (expected_kaggle = {expected_kaggle:.3f} dB)',
          flush=True)
    print('[done] Phase 3 ensemble complete.', flush=True)


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def main():
    args = parse_args()
    print(f'[env] torch={torch.__version__} cuda_available={torch.cuda.is_available()}',
          flush=True)
    if torch.cuda.is_available():
        print(f'[env] device={torch.cuda.get_device_name(0)} '
              f'capability={torch.cuda.get_device_capability(0)} '
              f'total_mem={torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB',
              flush=True)
    print(f'[env] mode={args.mode} batch_size={args.batch_size}', flush=True)

    # Install Restormer / CGNet arch files into the venv basicsr archs dir
    # so `from basicsr.models.archs.<X>_arch import Y` resolves for all three.
    _ensure_arch_installed()

    if args.mode == 'test':
        run_test_mode(args)
    elif args.mode == 'sanity':
        run_sanity_mode(args)
    elif args.mode == 'weight-search':
        run_weight_search(args)
    elif args.mode == 'submit':
        run_submit_mode(args)
    else:
        raise ValueError(f'Unknown mode: {args.mode}')


if __name__ == '__main__':
    main()
