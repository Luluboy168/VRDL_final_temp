#!/usr/bin/env python3
"""Phase 1 baseline inference: NAFNet-width64 single-forward on SIDD Benchmark.

Loads the NAFNet repo's basicsr (with archs/) by inserting the cloned NAFNet
directory at the head of sys.path. Wraps NAFNet with Local_Base (TLC) for
~0.1-0.3 dB free. Validates on N val blocks vs GT, then runs full benchmark
and writes Kaggle-format submission CSV (ID,BLOCK columns, BLOCK = base64 of
uint8 (256,256,3).tobytes()).
"""
import os
import sys
import time
import base64
import datetime
import argparse
from pathlib import Path

# --- Paths --------------------------------------------------------------------
PROJECT = Path('/home/luluboy/projects/vrdl_final').resolve()
# NAFNet's models/archs/ is symlinked into the venv's basicsr/models/, so no
# sys.path manipulation is needed -- basicsr.models.archs.NAFNet_arch resolves.

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from tqdm import tqdm
import pandas as pd

# Import after sys.path tweak so we pick up NAFNet's archs subpackage.
from basicsr.models.archs.NAFNet_arch import NAFNet
from basicsr.models.archs.local_arch import Local_Base


class NAFNetLocal(Local_Base, NAFNet):
    """NAFNet + Test-time Local Converter (TLC). TLC converts global pooling
    in SCA to a local sliding window at inference, giving ~0.1-0.3 dB PSNR."""

    def __init__(self, *args, train_size=(1, 3, 256, 256), fast_imp=False, **kwargs):
        Local_Base.__init__(self)
        NAFNet.__init__(self, *args, **kwargs)
        N, C, H, W = train_size
        base_size = (int(H * 1.5), int(W * 1.5))
        self.eval()
        self.convert(base_size=base_size, train_size=train_size, fast_imp=fast_imp)


# ------------------------------- args / paths ---------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', default=str(PROJECT / 'weights' / 'NAFNet-SIDD-width64.pth'))
    p.add_argument('--benchmark', default=str(PROJECT / 'data' / 'BenchmarkNoisyBlocksSrgb.mat'))
    p.add_argument('--val-noisy', default=str(PROJECT / 'data' / 'ValidationNoisyBlocksSrgb.mat'))
    p.add_argument('--val-gt', default=str(PROJECT / 'data' / 'ValidationGtBlocksSrgb.mat'))
    p.add_argument('--out-csv', default=str(PROJECT / 'submissions' / 'SubmitSrgb_phase1_baseline.csv'))
    p.add_argument('--log-csv', default=str(PROJECT / 'submissions' / 'log.csv'))
    p.add_argument('--runtime-log', default=str(PROJECT / 'logs' / 'phase1_runtime.txt'))
    p.add_argument('--sanity-blocks', type=int, default=8,
                   help='Number of val blocks for the pre-flight PSNR check.')
    p.add_argument('--val-subset-blocks', type=int, default=32,
                   help='Number of val blocks for the expected-PSNR estimate logged to log.csv.')
    p.add_argument('--skip-validation', action='store_true',
                   help='Skip the validation sanity check (NOT recommended).')
    p.add_argument('--amp', action='store_true', default=True,
                   help='Use mixed precision autocast (default on).')
    p.add_argument('--no-amp', dest='amp', action='store_false')
    return p.parse_args()


# --------------------------------- model -------------------------------------
def build_model(weights_path):
    print('[model] Building NAFNet-width64 + TLC ...', flush=True)
    model = NAFNetLocal(
        img_channel=3, width=64,
        enc_blk_nums=[2, 2, 4, 8],
        middle_blk_num=12,
        dec_blk_nums=[2, 2, 2, 2],
        train_size=(1, 3, 256, 256),
        fast_imp=False,
    )
    print(f'[model] Loading checkpoint: {weights_path}', flush=True)
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=False)
    # Prefer EMA weights when available; fall back to raw params.
    if isinstance(ckpt, dict) and 'params_ema' in ckpt:
        state = ckpt['params_ema']
        src = 'params_ema'
    elif isinstance(ckpt, dict) and 'params' in ckpt:
        state = ckpt['params']
        src = 'params'
    else:
        state = ckpt
        src = 'raw_state_dict'
    print(f'[model] Loading weights from key: {src}', flush=True)
    res = model.load_state_dict(state, strict=True)
    print(f'[model] load_state_dict OK: {res}', flush=True)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
        print(f'[model] Moved to CUDA: {torch.cuda.get_device_name(0)}', flush=True)
    else:
        print('[model] WARNING: CUDA not available, using CPU', flush=True)
    return model


# --------------------------------- inference ---------------------------------
@torch.no_grad()
def denoise_block(model, block_uint8_hwc, use_amp=True):
    """block_uint8_hwc: (H,W,3) uint8 numpy. Returns (H,W,3) uint8 numpy."""
    # uint8 HWC -> float CHW [0,1]
    x = torch.from_numpy(block_uint8_hwc).permute(2, 0, 1).contiguous().float().div_(255.0)
    x = x.unsqueeze(0)  # (1,3,H,W)
    if torch.cuda.is_available():
        x = x.cuda(non_blocking=True)
    if use_amp and torch.cuda.is_available():
        with torch.amp.autocast('cuda', dtype=torch.float16):
            y = model(x)
        y = y.float()
    else:
        y = model(x)
    y = y.clamp_(0.0, 1.0).mul_(255.0).round_()
    y = y.squeeze(0).permute(1, 2, 0).contiguous()  # (H,W,3)
    y = y.to(torch.uint8).cpu().numpy()
    return y


def compute_psnr_uint8(a, b):
    """PSNR on uint8 RGB arrays (max=255)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse <= 0:
        return float('inf')
    return 10.0 * np.log10((255.0 ** 2) / mse)


# --------------------------------- main --------------------------------------
def main():
    args = parse_args()
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.runtime_log).parent.mkdir(parents=True, exist_ok=True)

    print(f'[env] torch={torch.__version__} cuda_available={torch.cuda.is_available()}', flush=True)
    if torch.cuda.is_available():
        print(f'[env] device={torch.cuda.get_device_name(0)} capability={torch.cuda.get_device_capability(0)}', flush=True)

    model = build_model(args.weights)

    # ---------------- pre-flight validation sanity check ----------------------
    val_psnr_sanity = None
    val_psnr_subset = None
    if not args.skip_validation:
        print('[val] Loading validation .mat files ...', flush=True)
        val_noisy = sio.loadmat(args.val_noisy)['ValidationNoisyBlocksSrgb']
        val_gt = sio.loadmat(args.val_gt)['ValidationGtBlocksSrgb']
        assert val_noisy.shape == val_gt.shape == (40, 32, 256, 256, 3)
        print(f'[val] shapes={val_noisy.shape} dtype={val_noisy.dtype}', flush=True)

        # Sanity: first N blocks from image 0
        n_sanity = args.sanity_blocks
        psnrs = []
        psnrs_noisy = []
        print(f'[val] Sanity check on first {n_sanity} blocks of image 0 ...', flush=True)
        for j in range(n_sanity):
            noisy = val_noisy[0, j]
            gt = val_gt[0, j]
            denoised = denoise_block(model, noisy, use_amp=args.amp)
            p = compute_psnr_uint8(denoised, gt)
            p_in = compute_psnr_uint8(noisy, gt)
            psnrs.append(p)
            psnrs_noisy.append(p_in)
            print(f'[val] block[0,{j}]: noisy_psnr={p_in:.3f}  denoised_psnr={p:.3f}', flush=True)
        val_psnr_sanity = float(np.mean(psnrs))
        mean_noisy = float(np.mean(psnrs_noisy))
        print(f'[val] SANITY mean denoised PSNR = {val_psnr_sanity:.3f} dB (noisy baseline {mean_noisy:.3f} dB)', flush=True)
        if val_psnr_sanity < 39.0:
            print(f'[val] WARNING: sanity PSNR {val_psnr_sanity:.3f} < 39 dB. '
                  f'Expected ~40.30 dB for NAFNet-width64 on SIDD val. '
                  f'Possible format issue. ABORTING to debug.', flush=True)
            sys.exit(2)

        # Larger subset for the log.csv expected-Kaggle-PSNR estimate.
        n_subset = args.val_subset_blocks
        if n_subset > n_sanity:
            psnrs_sub = list(psnrs)
            i_img = 0
            j = n_sanity
            pbar = tqdm(total=n_subset - n_sanity, desc='[val subset]', leave=False)
            while len(psnrs_sub) < n_subset:
                if j >= 32:
                    i_img += 1
                    j = 0
                noisy = val_noisy[i_img, j]
                gt = val_gt[i_img, j]
                denoised = denoise_block(model, noisy, use_amp=args.amp)
                psnrs_sub.append(compute_psnr_uint8(denoised, gt))
                j += 1
                pbar.update(1)
            pbar.close()
            val_psnr_subset = float(np.mean(psnrs_sub))
            print(f'[val] {n_subset}-block subset mean PSNR = {val_psnr_subset:.3f} dB', flush=True)
        else:
            val_psnr_subset = val_psnr_sanity

        del val_noisy, val_gt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print('[val] Skipped (--skip-validation)', flush=True)

    # ---------------- full benchmark inference --------------------------------
    print(f'[bench] Loading {args.benchmark} ...', flush=True)
    bench = sio.loadmat(args.benchmark)['BenchmarkNoisyBlocksSrgb']
    assert bench.shape == (40, 32, 256, 256, 3) and bench.dtype == np.uint8
    print(f'[bench] shape={bench.shape}', flush=True)

    n_imgs, n_blocks = bench.shape[0], bench.shape[1]
    output_blocks_b64 = []
    t0 = time.time()
    pbar = tqdm(total=n_imgs * n_blocks, desc='[bench]', mininterval=1.0)
    for i in range(n_imgs):
        for j in range(n_blocks):
            in_block = bench[i, j, :, :, :]
            out_block = denoise_block(model, in_block, use_amp=args.amp)
            assert out_block.shape == in_block.shape, \
                f'shape mismatch i={i} j={j}: {out_block.shape} vs {in_block.shape}'
            assert out_block.dtype == in_block.dtype, \
                f'dtype mismatch i={i} j={j}: {out_block.dtype} vs {in_block.dtype}'
            b64 = base64.b64encode(out_block.tobytes()).decode('utf-8')
            output_blocks_b64.append(b64)
            pbar.update(1)
    pbar.close()
    elapsed = time.time() - t0
    n_total = len(output_blocks_b64)
    print(f'[bench] Done. {n_total} blocks in {elapsed:.1f} s ({elapsed/n_total*1000:.1f} ms/block)', flush=True)
    assert n_total == 1280, f'Expected 1280 blocks, got {n_total}'

    # ---------------- write submission CSV ------------------------------------
    df = pd.DataFrame()
    df['ID'] = np.arange(n_total)
    df['BLOCK'] = output_blocks_b64
    df.to_csv(args.out_csv, index=False)
    out_size = os.path.getsize(args.out_csv)
    print(f'[submit] Wrote {args.out_csv} ({out_size/1e6:.1f} MB, {n_total+1} lines incl. header)', flush=True)

    # ---------------- write logs ---------------------------------------------
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    with open(args.runtime_log, 'w') as f:
        f.write('phase1_baseline NAFNet-width64+TLC\n')
        f.write(f'timestamp_utc: {datetime.datetime.utcnow().isoformat()}Z\n')
        f.write(f'device: {device_name}\n')
        f.write(f'torch: {torch.__version__}\n')
        f.write(f'val_sanity_psnr_8blk: {val_psnr_sanity}\n')
        f.write(f'val_subset_psnr_{args.val_subset_blocks}blk: {val_psnr_subset}\n')
        f.write(f'benchmark_elapsed_sec: {elapsed:.2f}\n')
        f.write(f'blocks_per_sec: {n_total/elapsed:.2f}\n')
        f.write(f'out_csv: {args.out_csv}\n')
        f.write(f'out_csv_bytes: {out_size}\n')
    print(f'[log] Wrote runtime log to {args.runtime_log}', flush=True)

    # Append to log.csv
    log_row = {
        'timestamp': datetime.datetime.utcnow().isoformat() + 'Z',
        'phase': 'phase1_baseline',
        'config': 'NAFNet-width64 + TLC, single-forward, no TTA, amp=' + str(args.amp),
        'val_psnr': val_psnr_subset if val_psnr_subset is not None else '',
        'expected_kaggle_psnr': val_psnr_subset if val_psnr_subset is not None else '',
        'csv_path': args.out_csv,
    }
    log_cols = ['timestamp', 'phase', 'config', 'val_psnr', 'expected_kaggle_psnr', 'csv_path']
    if os.path.exists(args.log_csv):
        log_df = pd.read_csv(args.log_csv)
        log_df = pd.concat([log_df, pd.DataFrame([log_row])], ignore_index=True)
    else:
        log_df = pd.DataFrame([log_row], columns=log_cols)
    log_df.to_csv(args.log_csv, index=False)
    print(f'[log] Appended to {args.log_csv}', flush=True)

    print('[done] Phase 1 complete.', flush=True)


if __name__ == '__main__':
    main()
