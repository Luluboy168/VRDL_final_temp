#!/usr/bin/env python3
"""Phase 5 v3 inference: Phase 3 ensemble + Hann-window patch inference.

This is a near-copy of Phase 3's `infer_ensemble.py` with ONE addition:
configurable per-block patch inference via a `--patch-mode` flag.

  * NAFNet-width64 + TLC  (Phase 1 reference, ~40.37 dB on Kaggle)
  * Restormer (CVPR'22, ~40.02 dB SIDD sRGB paper)
  * CascadedGaze / CGNet (TMLR'24, ~40.39 dB SIDD sRGB paper) + TLC

Phase 3 ensemble (Kaggle 40.5795 dB) used a single 256x256 forward per block.
NTIRE 2025 winner SRC-B observed that higher patch-overlap during inference
raises PSNR.  This v3 script lets us isolate that effect (Phase 5 v2 combined
multiple techniques and regressed by -0.23 dB; v3 changes only one thing).

Patch modes
-----------
  --patch-mode none
      Phase 3 baseline behaviour: one 256x256 forward per block.

  --patch-mode outer-pad   [Strategy A]
      Mirror-pad each 256x256 block to 256+2P (P=--outer-pad, default 32) so
      that the model sees a wider receptive field at borders. Then take the
      center 256x256 crop of the output. No Hann blending is applied here
      because there is only one forward per block; Hann-windowing the single
      output would attenuate the corners, which is what we want to AVOID.
      (Hann blending only makes sense when multiple overlapping crops cover
      the same pixel; that is Strategy B.)

  --patch-mode multi-crop  [Strategy B, default]
      For each 256x256 block, extract N overlapping --crop-size x --crop-size
      sub-windows on a regular grid with --stride. Run the model on each crop,
      then blend the outputs into a 256x256 accumulator weighted by a 2D Hann
      window centered on each crop, and normalize by the sum of windows.
      Defaults: crop=192, stride=32 -> 9 crops per block (3 x 3 grid), with
      50% overlap. ~9x compute per block; default --batch-size is reduced to
      8 so the effective forward batch is 8*9 = 72 (~26 GB on a 5090).

Modes
-----
  --mode test
      Forward a dummy 32x3x256x256 batch through each model and print
      per-model VRAM usage. Verifies that all three checkpoints load and
      run without error. No CSV is written.

  --mode sanity
      Stride-by-image val sample (default 10 images x 4 blocks = 40 blocks).
      Reports per-model 40-block PSNR plus the uniform-1/3 ensemble PSNR and
      delta vs best single. THIS V3 RUNS THE SANITY UNDER ALL THREE
      --patch-mode VALUES (none, outer-pad, multi-crop) so the gain (if any)
      is visible side by side as an ablation.

  --mode weight-search
      Same 40-block val sample. Caches each model's float32 outputs once
      under the *currently selected* --patch-mode (no re-forwards), then
      grid-searches the simplex (alpha+beta+gamma=1, step 0.1).

  --mode submit
      Loads weights from ensemble_weights.json (or uniform 1/3 if absent).
      Runs sanity for the selected --patch-mode AND for --patch-mode none
      (phase3 baseline), and aborts with exit code 3 if the v3 ensemble is
      worse than (a) the best single, or (b) the phase3 baseline ensemble
      PSNR on the same sample. Otherwise writes
      submissions/SubmitSrgb_phase5_v3.csv plus a log.csv row and a
      phase5_v3_runtime.txt entry.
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
# Phase 1 / Phase 2 / Phase 3 already rely on.
# -----------------------------------------------------------------------------
def _ensure_arch_installed():
    """Symlink restormer_arch.py and CGNet_arch.py into the venv's
    basicsr/models/archs/ directory if they aren't already there. Idempotent.
    Returns the path it operated on (for logging)."""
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
            continue
        try:
            dst.symlink_to(src)
            print(f'[arch-install] Symlinked {dst} -> {src}', flush=True)
        except OSError as e:
            import shutil
            shutil.copy2(src, dst)
            print(f'[arch-install] Symlink failed ({e}), copied {src} -> {dst}',
                  flush=True)
    return archs_dir


# -----------------------------------------------------------------------------
# Model construction helpers. Identical to Phase 3.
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
        LayerNorm_type='BiasFree',
        dual_pixel_task=False,
    )
    _load_state(model, weights_path, 'restormer')
    model.eval()
    return model


def build_cgnet(weights_path):
    """CascadedGaze (CGNet, TMLR'24) + TLC wrapper."""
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
# Patch-mode forward primitives.
#
# Each forward primitive takes a *single model* and a 256x256 uint8 batch on
# CUDA, and returns the model's fp32 [0,1] output as a [B,3,256,256] tensor on
# CUDA. The ensemble layer (below) then weight-averages these float32 outputs
# in float64 and quantizes ONCE at the very end.
#
# Why per-model patch forwarding (rather than per-ensemble): if we did the
# patch blending at the ensemble level, we'd need to keep N_models * N_crops
# tensors in memory simultaneously. Per-model is cleaner and lets us cache
# per-model fp32 outputs for weight-search.
# -----------------------------------------------------------------------------
def _hann2d(size, device, dtype=torch.float64):
    """Return a strictly-positive 2D Hann window of shape [size, size].

    NOTE on the +2 / [1:-1] trick: `torch.hann_window(N, periodic=False)` has
    hard zeros at indices 0 and N-1. Crop borders that are covered by only
    one window (the corners of the 256x256 block) then receive weight 0 in
    the accumulator and the normalization divides by ~0, giving wrong output
    at exactly the outermost row/column of the block. We avoid this by
    sampling N+2 points and dropping the zero endpoints, which yields a
    strictly-positive 1D window of length N (the original "raised cosine"
    interior). This matches the spec's intent of attenuating contributions
    near crop edges WITHOUT singularly zeroing them. Verified by synthetic
    test (constant uint8 -> constant uint8).
    """
    w = torch.hann_window(size + 2, periodic=False, device=device, dtype=dtype)[1:-1]
    return w[:, None] * w[None, :]


@torch.no_grad()
def single_forward_none(model, batch_uint8):
    """Phase 3 baseline forward. Returns fp32 [0,1] output [B,3,256,256] on CUDA."""
    x = batch_uint8.float().div_(255.0)
    y = model(x).float()
    return y.clamp(0.0, 1.0)


@torch.no_grad()
def single_forward_outer_pad(model, batch_uint8, pad=32):
    """Reflect-pad the input by `pad` on every side, forward, and center-crop.

    The intent here is purely to give the model more border context (so the
    last few rows/cols of the output don't suffer from zero-pad style edge
    artifacts inside the model). We do NOT apply a Hann window to the single
    output -- doing so would attenuate the corners of the 256x256 region and
    bias the result toward the center, which is undesirable.
    """
    B, C, H, W = batch_uint8.shape
    assert H == 256 and W == 256, f'Expected 256x256 input, got {H}x{W}'
    x = batch_uint8.float().div_(255.0)
    x_padded = F.pad(x, [pad, pad, pad, pad], mode='reflect')      # [B,3,H+2P,W+2P]
    y_padded = model(x_padded).float()                              # [B,3,H+2P,W+2P]
    y = y_padded[..., pad:pad + H, pad:pad + W]
    return y.clamp(0.0, 1.0)


@torch.no_grad()
def single_forward_multi_crop(model, batch_uint8, crop_size=192, stride=32):
    """Hann-window blended overlapping multi-crop inference (Strategy B).

    Steps:
      1. From each 256x256 block, extract overlapping `crop_size x crop_size`
         sub-windows on a regular grid with `stride`.
      2. Stack all crops from all batch elements into one big batch and run
         the model once.
      3. Blend the outputs back into a 256x256 accumulator, weighted by a 2D
         Hann window centered on each crop, and normalize by the sum of
         windows so that constant-input gives constant-output.

    All blending math is in float64; final clamp is delegated to the caller.

    Defaults: crop_size=192, stride=32, with H=W=256 -> 3x3 = 9 crops per
    block at 50% overlap.
    """
    B, C, H, W = batch_uint8.shape
    assert H == 256 and W == 256, f'Expected 256x256 input, got {H}x{W}'
    assert crop_size <= H and crop_size <= W
    assert (H - crop_size) % stride == 0 and (W - crop_size) % stride == 0, (
        f'(H-crop)/stride must be integer: H={H} crop={crop_size} stride={stride}')

    device = batch_uint8.device
    positions = [(i, j)
                 for i in range(0, H - crop_size + 1, stride)
                 for j in range(0, W - crop_size + 1, stride)]
    n_crops = len(positions)

    # Build big crop batch: [B * n_crops, 3, crop, crop]
    x = batch_uint8.float().div_(255.0)
    crop_list = []
    for (top, left) in positions:
        crop_list.append(x[..., top:top + crop_size, left:left + crop_size])
    big = torch.cat(crop_list, dim=0)  # [n_crops*B, 3, crop, crop]
    big_out = model(big).float()       # [n_crops*B, 3, crop, crop]

    # 2D Hann window, fp64 for safe accumulation
    win = _hann2d(crop_size, device=device, dtype=torch.float64)   # [crop, crop]

    out_accum = torch.zeros((B, C, H, W), dtype=torch.float64, device=device)
    win_accum = torch.zeros((H, W), dtype=torch.float64, device=device)

    for k, (top, left) in enumerate(positions):
        # k-th chunk of [B, 3, crop, crop] from the big_out
        y_k = big_out[k * B:(k + 1) * B].double()    # [B,3,crop,crop]
        out_accum[..., top:top + crop_size, left:left + crop_size] += y_k * win
        win_accum[top:top + crop_size, left:left + crop_size] += win

    out = out_accum / win_accum.clamp_min(1e-12)   # [B,3,H,W] fp64
    out = out.clamp_(0.0, 1.0).float()             # back to fp32 [0,1]
    return out


def _single_forward_dispatch(model, batch_uint8, patch_mode, *,
                             outer_pad=32, crop_size=192, stride=32):
    if patch_mode == 'none':
        return single_forward_none(model, batch_uint8)
    if patch_mode == 'outer-pad':
        return single_forward_outer_pad(model, batch_uint8, pad=outer_pad)
    if patch_mode == 'multi-crop':
        return single_forward_multi_crop(model, batch_uint8,
                                         crop_size=crop_size, stride=stride)
    raise ValueError(f'Unknown patch_mode: {patch_mode}')


@torch.no_grad()
def single_forward(model, batch_uint8, patch_mode='none', *,
                   outer_pad=32, crop_size=192, stride=32):
    """Per-model patch-mode forward. Returns (uint8, fp32_[0,1]) tuple.

    The uint8 is for PSNR-on-uint8 reporting; the fp32 is for caching so the
    ensemble layer can re-mix without re-running forwards.
    """
    y_fp32 = _single_forward_dispatch(model, batch_uint8, patch_mode,
                                       outer_pad=outer_pad,
                                       crop_size=crop_size, stride=stride)
    out_u8 = y_fp32.mul(255.0).round().to(torch.uint8)
    return out_u8, y_fp32


# -----------------------------------------------------------------------------
# Ensemble forward.
#
# Run each model under the selected patch_mode, then weight-average outputs in
# float64 and quantize ONCE at the end.
# -----------------------------------------------------------------------------
@torch.no_grad()
def ensemble_forward(models, weights, batch_uint8, patch_mode='none', *,
                     outer_pad=32, crop_size=192, stride=32):
    """Run all models on a uint8 batch and weight-average outputs in float64.

    Args:
        models: list of (name, nn.Module).
        weights: list of floats (one per model). Normalized internally.
        batch_uint8: [B,3,H,W] uint8 tensor on CUDA.
        patch_mode: one of 'none', 'outer-pad', 'multi-crop'.
    Returns:
        [B,3,H,W] uint8 tensor on CUDA (clamped + rounded).
    """
    B, C, H, W = batch_uint8.shape
    accum = torch.zeros((B, C, H, W), dtype=torch.float64, device=batch_uint8.device)
    total_w = 0.0
    for (name, m), w in zip(models, weights):
        if w == 0.0:
            continue
        y_fp32 = _single_forward_dispatch(m, batch_uint8, patch_mode,
                                           outer_pad=outer_pad,
                                           crop_size=crop_size, stride=stride)
        accum.add_(y_fp32.double(), alpha=float(w))
        total_w += float(w)
    accum.div_(total_w)
    accum.clamp_(0.0, 1.0).mul_(255.0).round_()
    return accum.to(torch.uint8)


# -----------------------------------------------------------------------------
# Data loading helpers (identical to Phase 3)
# -----------------------------------------------------------------------------
def load_mat_to_cuda(path, key, device='cuda'):
    """Load a .mat blocks file (N_img, N_blk, H, W, 3) uint8 and move to GPU."""
    arr = sio.loadmat(path)[key]
    assert arr.dtype == np.uint8, f'{path} dtype is {arr.dtype}, expected uint8'
    t = torch.from_numpy(arr)
    if device.startswith('cuda'):
        t = t.to(device, non_blocking=True)
    return t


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
    """Build a (B,3,256,256) uint8 GPU batch from stride-by-image sampling."""
    idxs = list(stride_by_image_indices(n_images, blocks_per_image))
    i_idx = torch.tensor([i for (i, j) in idxs], dtype=torch.long, device=val_noisy_gpu.device)
    j_idx = torch.tensor([j for (i, j) in idxs], dtype=torch.long, device=val_noisy_gpu.device)
    noisy = val_noisy_gpu[i_idx, j_idx]
    gt = val_gt_gpu[i_idx, j_idx]
    return blocks_to_nchw(noisy), blocks_to_nchw(gt), idxs


# -----------------------------------------------------------------------------
# CLI args
# -----------------------------------------------------------------------------
PATCH_MODES = ['none', 'outer-pad', 'multi-crop']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['test', 'sanity', 'weight-search', 'submit'],
                   default='sanity')
    p.add_argument('--batch-size', type=int, default=2,
                   help='Block batch size per ensemble forward. Default 8 because '
                        'multi-crop runs 9 forwards/block so effective forward batch '
                        'is 8*9 = 72 (still safe on a 5090). For --patch-mode none, '
                        'consider raising to 32 for matching Phase 3 throughput.')
    p.add_argument('--patch-mode', choices=PATCH_MODES, default='multi-crop',
                   help='Per-block patch inference strategy. multi-crop (default) '
                        'runs 9 overlapping 192x192 crops with Hann-window blending. '
                        'outer-pad reflects 256 -> 256+2P and center-crops. '
                        'none reproduces Phase 3 (one 256 forward per block).')
    p.add_argument('--outer-pad', type=int, default=32,
                   help='Strategy A reflect-pad width on each side (default 32, '
                        '256 -> 320).')
    p.add_argument('--crop-size', type=int, default=192,
                   help='Strategy B sub-window crop size (default 192).')
    p.add_argument('--stride', type=int, default=32,
                   help='Strategy B sub-window stride (default 32; with crop=192, '
                        'block=256 -> 9 crops).')
    p.add_argument('--nafnet-weights', default=str(PROJECT / 'weights' / 'NAFNet-SIDD-width64.pth'))
    p.add_argument('--restormer-weights', default=str(PROJECT / 'weights' / 'Restormer_SIDD.pth'))
    p.add_argument('--cgnet-weights', default=str(PROJECT / 'weights' / 'CGNet_SIDD.pth'))
    p.add_argument('--benchmark', default=str(PROJECT / 'data' / 'BenchmarkNoisyBlocksSrgb.mat'))
    p.add_argument('--val-noisy', default=str(PROJECT / 'data' / 'ValidationNoisyBlocksSrgb.mat'))
    p.add_argument('--val-gt', default=str(PROJECT / 'data' / 'ValidationGtBlocksSrgb.mat'))
    p.add_argument('--out-csv', default=str(PROJECT / 'submissions' / 'SubmitSrgb_phase5_v3.csv'))
    p.add_argument('--log-csv', default=str(PROJECT / 'submissions' / 'log.csv'))
    p.add_argument('--runtime-log', default=str(PROJECT / 'logs' / 'phase5_v3_runtime.txt'))
    p.add_argument('--weights-json', default=str(PROJECT / 'weights' / 'ensemble_weights.json'),
                   help='Path to JSON with {"weights": [alpha, beta, gamma]} '
                        'for submit mode. Default to uniform if missing.')
    p.add_argument('--sanity-images', type=int, default=10)
    p.add_argument('--sanity-blocks-per-image', type=int, default=4)
    p.add_argument('--grid-step', type=float, default=0.1,
                   help='Simplex grid step for weight-search (default 0.1 -> 66 combos).')
    p.add_argument('--phase3-baseline-psnr', type=float, default=None,
                   help='Reference Phase 3 baseline PSNR for the submit-mode safety '
                        'rail. If omitted, the script measures patch_mode=none on the '
                        'same val sample and uses that as the reference.')
    p.add_argument('--force-submit', action='store_true',
                   help='Allow --mode submit even when v3 underperforms best single or Phase 3 baseline.')
    p.add_argument('--compile', action='store_true',
                   help='torch.compile each model (slow first call, faster steady-state). '
                        'Off by default because per-batch shapes are static.')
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
    """Build all 3 models, run a dummy 32x3x256x256 batch through each.

    Also exercises each patch_mode once on a small batch to check sizes /
    VRAM. No PSNR is computed here.
    """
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

    # Now exercise each patch_mode through the ensemble forward
    for pm in PATCH_MODES:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        out = ensemble_forward(models, [1/3, 1/3, 1/3], dummy, patch_mode=pm,
                                outer_pad=args.outer_pad,
                                crop_size=args.crop_size, stride=args.stride)
        torch.cuda.synchronize()
        dt = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f'[test] ensemble  patch_mode={pm:11s}: out_shape={tuple(out.shape)} '
              f'dtype={out.dtype} elapsed={dt*1000:.0f} ms peak_alloc={peak:.2f} GB',
              flush=True)

    # Synthetic correctness check for multi-crop Hann blending:
    # a constant uint8 block should be (approximately) preserved.
    print('[test] Multi-crop Hann blending math sanity (constant input -> constant output) ...',
          flush=True)
    const_val = 128
    const = torch.full((1, 3, H, W), const_val, dtype=torch.uint8, device='cuda')
    # Use an identity "model" via a closure to test the blending logic alone.
    class _Identity(torch.nn.Module):
        def forward(self, x): return x
    id_model = _Identity().cuda().eval()
    y_fp32 = single_forward_multi_crop(id_model, const,
                                        crop_size=args.crop_size, stride=args.stride)
    y_u8 = y_fp32.mul(255.0).round().to(torch.uint8)
    n_diff = (y_u8 != const_val).sum().item()
    max_abs = (y_u8.float() - const_val).abs().max().item()
    if n_diff == 0:
        print(f'[test] Hann blending: PASS (constant {const_val} -> exact constant)',
              flush=True)
    else:
        print(f'[test] Hann blending: {n_diff} pixels differ, max_abs={max_abs:.2f} '
              f'(expected 0; small rounding is ok if max_abs <= 1)', flush=True)
        if max_abs > 1:
            print(f'[test] WARN: Hann blending math may be wrong (max_abs > 1)', flush=True)

    print('[test] PASS', flush=True)


# -----------------------------------------------------------------------------
# Mode: sanity (stride-by-image val PSNR for each single model + ensemble)
# -----------------------------------------------------------------------------
def _gpu_uint8_to_numpy(t):
    """(B,3,H,W) uint8 cuda -> (B,H,W,3) uint8 numpy on CPU."""
    return t.permute(0, 2, 3, 1).contiguous().cpu().numpy()


def per_model_val_psnrs(models, val_noisy_gpu, val_gt_gpu, n_images, bpi, batch_size,
                         patch_mode, *, outer_pad=32, crop_size=192, stride=32):
    """Run each model + the uniform-1/3 ensemble on the stride-by-image sample
    under a given patch_mode.

    Returns dict {model_name: float_psnr, 'ensemble_uniform': float_psnr,
                  'noisy': float_psnr, 'idxs': [...]}
    Also returns the fp32 per-block per-model outputs (in [0,1]) on CPU so
    that weight-search can re-mix them without re-running forwards.
    """
    noisy_nchw, gt_nchw, idxs = gather_sanity_blocks(val_noisy_gpu, val_gt_gpu, n_images, bpi)
    B = noisy_nchw.shape[0]
    gt_np = _gpu_uint8_to_numpy(gt_nchw)
    noisy_np = _gpu_uint8_to_numpy(noisy_nchw)

    noisy_psnrs = np.array(
        [compute_psnr_uint8(noisy_np[k], gt_np[k]) for k in range(B)], dtype=np.float64)

    per_model_uint8 = {name: torch.empty_like(noisy_nchw) for (name, _) in models}
    per_model_fp32 = {name: torch.empty((B, 3, 256, 256), dtype=torch.float32) for (name, _) in models}

    print(f'[sanity:{patch_mode}] Running {B} blocks through each model '
          f'(batch_size={batch_size}) ...', flush=True)
    for start in tqdm(range(0, B, batch_size), desc=f'[sanity:{patch_mode}]', mininterval=1.0):
        end = min(start + batch_size, B)
        sub = noisy_nchw[start:end]
        for name, m in models:
            out_u8, out_fp32 = single_forward(m, sub, patch_mode=patch_mode,
                                                outer_pad=outer_pad,
                                                crop_size=crop_size, stride=stride)
            per_model_uint8[name][start:end] = out_u8
            per_model_fp32[name][start:end] = out_fp32.cpu()

    psnrs = {'noisy': float(noisy_psnrs.mean()), 'idxs': idxs, 'patch_mode': patch_mode}
    for name, _ in models:
        np_arr = _gpu_uint8_to_numpy(per_model_uint8[name])
        psnrs[name] = float(np.mean(
            [compute_psnr_uint8(np_arr[k], gt_np[k]) for k in range(B)]))

    # Uniform 1/3 ensemble PSNR from cached fp32 outputs
    accum = torch.zeros((B, 3, 256, 256), dtype=torch.float64)
    n = len(models)
    for name, _ in models:
        accum.add_(per_model_fp32[name].double(), alpha=1.0 / n)
    accum.clamp_(0.0, 1.0).mul_(255.0).round_()
    ens_u8 = accum.to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()
    psnrs['ensemble_uniform'] = float(np.mean(
        [compute_psnr_uint8(ens_u8[k], gt_np[k]) for k in range(B)]))

    return psnrs, per_model_fp32, gt_np


def _print_psnr_block(psnrs, n):
    """Pretty-print a single patch-mode's per-model + ensemble PSNRs."""
    pm = psnrs['patch_mode']
    print(f'  [{pm:11s}] noisy      : {psnrs["noisy"]:.4f} dB', flush=True)
    print(f'  [{pm:11s}] NAFNet     : {psnrs["nafnet"]:.4f} dB', flush=True)
    print(f'  [{pm:11s}] Restormer  : {psnrs["restormer"]:.4f} dB', flush=True)
    print(f'  [{pm:11s}] CGNet      : {psnrs["cgnet"]:.4f} dB', flush=True)
    print(f'  [{pm:11s}] ensemble1/3: {psnrs["ensemble_uniform"]:.4f} dB', flush=True)
    best_single = max(psnrs['nafnet'], psnrs['restormer'], psnrs['cgnet'])
    delta = psnrs['ensemble_uniform'] - best_single
    print(f'  [{pm:11s}] delta(ens-best_single): {delta:+.4f} dB '
          f'(best_single={best_single:.4f})', flush=True)


def run_sanity_mode(args, _models=None, _val_noisy=None, _val_gt=None,
                    _ablation=True, _selected_pm_only=False):
    """Stride-by-image val PSNR sanity.

    If _ablation=True (default), runs ALL three patch_modes for an ablation
    table. If _selected_pm_only=True, runs only args.patch_mode (faster).

    Returns: dict {patch_mode: psnrs_dict}, dict {patch_mode: per_model_fp32},
             gt_np, idxs
    """
    if _models is None:
        models = build_all(args, do_compile=args.compile)
    else:
        models = _models

    if _val_noisy is None or _val_gt is None:
        print('[sanity] Loading validation .mat files onto GPU ...', flush=True)
        val_noisy = load_mat_to_cuda(args.val_noisy, 'ValidationNoisyBlocksSrgb')
        val_gt = load_mat_to_cuda(args.val_gt, 'ValidationGtBlocksSrgb')
    else:
        val_noisy, val_gt = _val_noisy, _val_gt
    assert val_noisy.shape == val_gt.shape == (40, 32, 256, 256, 3)

    modes_to_run = [args.patch_mode] if _selected_pm_only else list(PATCH_MODES)
    if _ablation and args.patch_mode not in modes_to_run:
        modes_to_run = list(PATCH_MODES)   # ensure args.patch_mode is included

    all_psnrs = {}
    all_fp32 = {}
    gt_np = None
    idxs = None
    for pm in modes_to_run:
        t0 = time.time()
        psnrs, per_model_fp32, gt_np_pm = per_model_val_psnrs(
            models, val_noisy, val_gt,
            args.sanity_images, args.sanity_blocks_per_image,
            args.batch_size, patch_mode=pm,
            outer_pad=args.outer_pad, crop_size=args.crop_size, stride=args.stride)
        elapsed = time.time() - t0
        all_psnrs[pm] = psnrs
        all_fp32[pm] = per_model_fp32
        if gt_np is None:
            gt_np = gt_np_pm
            idxs = psnrs['idxs']
        print(f'[sanity:{pm}] {len(idxs)} blocks, elapsed {elapsed:.1f} s', flush=True)

    # Side-by-side ablation print
    print('', flush=True)
    print(f'=== Patch-mode ablation ({len(idxs)} stride-by-image val blocks) ===',
          flush=True)
    for pm in modes_to_run:
        print('', flush=True)
        _print_psnr_block(all_psnrs[pm], n=len(idxs))

    if len(modes_to_run) > 1:
        print('', flush=True)
        print('Summary of uniform-1/3 ensemble PSNR by patch_mode:', flush=True)
        baseline = all_psnrs.get('none', {}).get('ensemble_uniform', None)
        for pm in modes_to_run:
            ep = all_psnrs[pm]['ensemble_uniform']
            extra = ''
            if baseline is not None and pm != 'none':
                extra = f' (delta vs none: {ep - baseline:+.4f} dB)'
            print(f'  {pm:11s} : {ep:.4f} dB{extra}', flush=True)
    print('', flush=True)

    return all_psnrs, all_fp32, gt_np, idxs


# -----------------------------------------------------------------------------
# Mode: weight-search (simplex grid)
# -----------------------------------------------------------------------------
def simplex_grid(step):
    """Yield (a, b, c) with a+b+c == 1 on a step-spaced grid. step like 0.1."""
    n = int(round(1.0 / step))
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            a, b, c = i / n, j / n, k / n
            yield (a, b, c)


def run_weight_search(args):
    """Cache per-model fp32 outputs under the SELECTED patch_mode, then sweep."""
    all_psnrs, all_fp32, gt_np, idxs = run_sanity_mode(args, _ablation=False,
                                                       _selected_pm_only=True)
    psnrs = all_psnrs[args.patch_mode]
    per_model_fp32 = all_fp32[args.patch_mode]

    print('', flush=True)
    print(f'[weight-search] Searching simplex grid under patch_mode={args.patch_mode} ...',
          flush=True)
    B = per_model_fp32['nafnet'].shape[0]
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
    print(f'[weight-search] Top 10 weight combos (nafnet, restormer, cgnet) '
          f'under patch_mode={args.patch_mode}:', flush=True)
    for i, r in enumerate(results[:10]):
        a, b, c = r['weights']
        marker = '  *' if i == 0 else '   '
        print(f'  {marker} ({a:.2f}, {b:.2f}, {c:.2f}) -> {r["psnr"]:.4f} dB',
              flush=True)

    best = results[0]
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

    # NOTE: v3 weight-search writes to a *patch-mode-tagged* JSON to avoid
    # clobbering Phase 3's ensemble_weights.json. The submit step still
    # prefers `ensemble_weights.json` (Phase 3's) unless --weights-json
    # points elsewhere.
    out_json_path = Path(args.weights_json)
    tagged = out_json_path.parent / f'ensemble_weights_phase5_v3_{args.patch_mode}.json'
    tagged.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'weights': list(best['weights']),
        'order': ['nafnet', 'restormer', 'cgnet'],
        'val_psnr': best['psnr'],
        'grid_step': args.grid_step,
        'n_blocks': B,
        'patch_mode': args.patch_mode,
        'outer_pad': args.outer_pad,
        'crop_size': args.crop_size,
        'stride': args.stride,
        'timestamp_utc': datetime.datetime.utcnow().isoformat() + 'Z',
    }
    with open(tagged, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'[weight-search] Saved best weights to {tagged}', flush=True)
    return best


# -----------------------------------------------------------------------------
# Mode: submit (full benchmark inference)
# -----------------------------------------------------------------------------
def run_submit_mode(args):
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.runtime_log).parent.mkdir(parents=True, exist_ok=True)

    # Resolve ensemble weights. Phase 3's JSON has (0.30, 0.40, 0.30).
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

    # ---- sanity gate: measure BOTH patch_mode=none (phase3 ref) and
    #      args.patch_mode (the v3 candidate) on the same val sample. ----
    # We force the ablation to include both 'none' and the selected mode.
    pm_selected = args.patch_mode
    print(f'[submit] Running sanity ablation under patch_mode in {{none, {pm_selected}}} ...',
          flush=True)
    # Build models once and reuse for sanity + benchmark.
    models = build_all(args, do_compile=args.compile)
    print('[submit] Loading validation .mat files onto GPU ...', flush=True)
    val_noisy = load_mat_to_cuda(args.val_noisy, 'ValidationNoisyBlocksSrgb')
    val_gt = load_mat_to_cuda(args.val_gt, 'ValidationGtBlocksSrgb')

    # Manually run the two needed patch modes (none + selected) using
    # per_model_val_psnrs to avoid wasted forwards.
    needed_modes = ['none']
    if pm_selected != 'none':
        needed_modes.append(pm_selected)
    all_psnrs = {}
    all_fp32 = {}
    gt_np = None
    idxs = None
    for pm in needed_modes:
        t0 = time.time()
        psnrs, per_model_fp32, gt_np_pm = per_model_val_psnrs(
            models, val_noisy, val_gt,
            args.sanity_images, args.sanity_blocks_per_image,
            args.batch_size, patch_mode=pm,
            outer_pad=args.outer_pad, crop_size=args.crop_size, stride=args.stride)
        elapsed = time.time() - t0
        all_psnrs[pm] = psnrs
        all_fp32[pm] = per_model_fp32
        if gt_np is None:
            gt_np = gt_np_pm
            idxs = psnrs['idxs']
        print(f'[sanity:{pm}] {len(idxs)} blocks, elapsed {elapsed:.1f} s', flush=True)

    print('', flush=True)
    print(f'=== Submit sanity ({len(idxs)} stride-by-image val blocks) ===', flush=True)
    for pm in needed_modes:
        print('', flush=True)
        _print_psnr_block(all_psnrs[pm], n=len(idxs))
    print('', flush=True)

    # Configured-weight ensemble PSNR for each patch_mode.
    B = all_fp32[needed_modes[0]]['nafnet'].shape[0]
    def cfg_ensemble_psnr(per_model_fp32):
        accum = torch.zeros((B, 3, 256, 256), dtype=torch.float64)
        total_w = 0.0
        for name, w in zip(order, weights):
            if w == 0.0: continue
            accum.add_(per_model_fp32[name].double(), alpha=float(w))
            total_w += float(w)
        accum.div_(total_w)
        accum.clamp_(0.0, 1.0).mul_(255.0).round_()
        u8 = accum.to(torch.uint8).permute(0, 2, 3, 1).contiguous().numpy()
        return float(np.mean([compute_psnr_uint8(u8[k], gt_np[k]) for k in range(B)]))

    cfg_psnr_baseline = cfg_ensemble_psnr(all_fp32['none'])
    cfg_psnr_v3 = cfg_ensemble_psnr(all_fp32[pm_selected]) if pm_selected != 'none' else cfg_psnr_baseline

    # If user passed --phase3-baseline-psnr, override the baseline reference
    # with that number (e.g. their known Kaggle-style number).
    ref_baseline = args.phase3_baseline_psnr if args.phase3_baseline_psnr is not None else cfg_psnr_baseline

    best_single = max(all_psnrs[pm_selected]['nafnet'],
                       all_psnrs[pm_selected]['restormer'],
                       all_psnrs[pm_selected]['cgnet'])
    best_name = max(['nafnet', 'restormer', 'cgnet'],
                     key=lambda k: all_psnrs[pm_selected][k])
    delta_vs_single = cfg_psnr_v3 - best_single
    delta_vs_phase3 = cfg_psnr_v3 - ref_baseline

    print(f'[submit] patch_mode={pm_selected}', flush=True)
    print(f'[submit] Configured-ensemble (none baseline) PSNR : {cfg_psnr_baseline:.4f} dB', flush=True)
    print(f'[submit] Configured-ensemble (v3 patch_mode)  PSNR: {cfg_psnr_v3:.4f} dB', flush=True)
    print(f'[submit] Reference baseline for safety rail        : {ref_baseline:.4f} dB '
          f'({"user-supplied" if args.phase3_baseline_psnr is not None else "measured at patch_mode=none"})',
          flush=True)
    print(f'[submit] Best single ({best_name})              : {best_single:.4f} dB', flush=True)
    print(f'[submit] Delta vs best single                 : {delta_vs_single:+.4f} dB', flush=True)
    print(f'[submit] Delta vs Phase 3 baseline            : {delta_vs_phase3:+.4f} dB', flush=True)

    aborts = []
    if delta_vs_single < 0:
        aborts.append(f'v3 ensemble PSNR ({cfg_psnr_v3:.4f}) < best single '
                       f'({best_single:.4f}, {best_name}) by {delta_vs_single:+.4f} dB')
    if delta_vs_phase3 < 0:
        aborts.append(f'v3 ensemble PSNR ({cfg_psnr_v3:.4f}) < phase3 baseline '
                       f'({ref_baseline:.4f}) by {delta_vs_phase3:+.4f} dB')
    if aborts and not args.force_submit:
        print('', flush=True)
        print('[submit] ABORT (one or more safety rails tripped):', flush=True)
        for line in aborts:
            print(f'  - {line}', flush=True)
        print('[submit] Re-run with --force-submit to override.', flush=True)
        sys.exit(3)

    # ---- full benchmark --------------------------------------------------
    # Drop sanity-stage references to free VRAM
    del all_fp32
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f'[bench] Loading benchmark .mat onto GPU ...', flush=True)
    bench = load_mat_to_cuda(args.benchmark, 'BenchmarkNoisyBlocksSrgb')
    assert bench.shape == (40, 32, 256, 256, 3)
    bench_flat = bench.reshape(-1, 256, 256, 3)
    n_total = bench_flat.shape[0]
    bench_nchw = blocks_to_nchw(bench_flat)

    out_blocks_u8 = torch.empty_like(bench_nchw, device='cuda')
    t0 = time.time()
    pbar = tqdm(total=n_total, desc=f'[bench bs={args.batch_size} pm={pm_selected}]',
                 mininterval=1.0)
    for start in range(0, n_total, args.batch_size):
        end = min(start + args.batch_size, n_total)
        sub = bench_nchw[start:end]
        out_blocks_u8[start:end] = ensemble_forward(models, weights, sub,
                                                     patch_mode=pm_selected,
                                                     outer_pad=args.outer_pad,
                                                     crop_size=args.crop_size,
                                                     stride=args.stride)
        pbar.update(end - start)
    pbar.close()
    elapsed = time.time() - t0
    print(f'[bench] Done. {n_total} blocks in {elapsed:.1f} s '
          f'({elapsed/n_total*1000:.1f} ms/block)', flush=True)
    assert n_total == 1280

    out_hwc = out_blocks_u8.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    assert out_hwc.shape == (1280, 256, 256, 3) and out_hwc.dtype == np.uint8
    output_blocks_b64 = [base64.b64encode(out_hwc[k].tobytes()).decode('utf-8')
                         for k in range(n_total)]

    # CSV byte-identical format to Phase 1 / Phase 3
    df = pd.DataFrame()
    df['ID'] = np.arange(n_total)
    df['BLOCK'] = output_blocks_b64
    df.to_csv(args.out_csv, index=False)
    out_size = os.path.getsize(args.out_csv)
    print(f'[submit] Wrote {args.out_csv} ({out_size/1e6:.1f} MB)', flush=True)

    # Runtime log
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    with open(args.runtime_log, 'w') as f:
        f.write(f'phase5_v3 NAFNet-w64+TLC + Restormer + CGNet+TLC, Hann-patch\n')
        f.write(f'timestamp_utc: {datetime.datetime.utcnow().isoformat()}Z\n')
        f.write(f'device: {device_name}\n')
        f.write(f'torch: {torch.__version__}\n')
        f.write(f'weights: {dict(zip(order, [round(w,4) for w in weights]))}\n')
        f.write(f'batch_size: {args.batch_size}\n')
        f.write(f'patch_mode: {pm_selected}\n')
        f.write(f'outer_pad: {args.outer_pad}\n')
        f.write(f'crop_size: {args.crop_size}\n')
        f.write(f'stride: {args.stride}\n')
        f.write(f'val_sanity_psnr_per_model_per_patch_mode:\n')
        for pm in needed_modes:
            for k in ['nafnet', 'restormer', 'cgnet', 'ensemble_uniform']:
                f.write(f'  {pm}/{k}: {all_psnrs[pm][k]:.4f}\n')
        f.write(f'val_configured_ensemble_psnr_none:     {cfg_psnr_baseline:.4f}\n')
        f.write(f'val_configured_ensemble_psnr_v3({pm_selected}): {cfg_psnr_v3:.4f}\n')
        f.write(f'val_delta_v3_vs_phase3: {delta_vs_phase3:+.4f}\n')
        f.write(f'val_delta_v3_vs_best_single: {delta_vs_single:+.4f}\n')
        f.write(f'benchmark_elapsed_sec: {elapsed:.2f}\n')
        f.write(f'blocks_per_sec: {n_total/elapsed:.2f}\n')
        f.write(f'out_csv: {args.out_csv}\n')
        f.write(f'out_csv_bytes: {out_size}\n')
    print(f'[log] Wrote runtime log to {args.runtime_log}', flush=True)

    # log.csv append. Use empirical val->Kaggle gap of -0.70 dB.
    expected_kaggle = cfg_psnr_v3 - 0.70
    cfg_str = ('NAFNet-w64+TLC + Restormer + CGNet+TLC, '
               f'weights=({weights[0]:.2f},{weights[1]:.2f},{weights[2]:.2f}), '
               f'bs={args.batch_size}, patch_mode={pm_selected}, '
               f'outer_pad={args.outer_pad}, crop={args.crop_size}, stride={args.stride}')
    log_row = {
        'timestamp': datetime.datetime.utcnow().isoformat() + 'Z',
        'phase': 'phase5_v3',
        'config': cfg_str,
        'val_psnr': cfg_psnr_v3,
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
    print('[done] Phase 5 v3 (Hann-patch) ensemble complete.', flush=True)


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
    print(f'[env] mode={args.mode} batch_size={args.batch_size} '
          f'patch_mode={args.patch_mode} outer_pad={args.outer_pad} '
          f'crop_size={args.crop_size} stride={args.stride}', flush=True)

    _ensure_arch_installed()

    if args.mode == 'test':
        run_test_mode(args)
    elif args.mode == 'sanity':
        run_sanity_mode(args, _ablation=True, _selected_pm_only=False)
    elif args.mode == 'weight-search':
        run_weight_search(args)
    elif args.mode == 'submit':
        run_submit_mode(args)
    else:
        raise ValueError(f'Unknown mode: {args.mode}')


if __name__ == '__main__':
    main()
