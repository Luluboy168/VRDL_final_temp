#!/usr/bin/env python3
"""Phase 2 inference: NAFNet-width64 + TLC + geometric self-ensemble TTA.

For each input block we perform N forward passes on N geometric variants,
invert each transform on the output, and average in float64 before
clamp/round/quantization to uint8. No autocast/AMP: pure fp32 forwards on a
5090 with float64 accumulator. Same CSV format as Phase 1 baseline.

Ensemble options (--ensemble):
  x1      : identity only (== Phase 1, but pure fp32; useful for A/B test)
  x2      : identity + 180-degree rotation (preserves H/W; safest non-trivial TTA)
  x4_rot  : 4 rotations {0, 90, 180, 270}
  x8      : 4 rotations x 2 flips (full D4 group; matches the original Phase 2)

EMPIRICAL FINDING (May 19 debug run): on this NAFNet-width64 SIDD checkpoint,
TTA *degrades* PSNR on the validation set when averaged across many scenes
(see logs/phase2_runtime.txt). The original Phase 2 (x8) submission scored
39.55 dB vs Phase 1's 40.37 dB on Kaggle - a -0.82 dB regression. The earlier
+0.34 dB delta seen on 32 sanity blocks was an artifact of sampling only
image 0 of the validation set, which happens to be one of the few images
where TTA helps. The fix is to sample sanity blocks across multiple images
(stride-by-image), which now reveals the regression and aborts submit mode.

Modes:
  --mode test    : run the geometric transform self-inverse unit test only
  --mode sanity  : test + run TTA on a stride-by-image val sample; print
                   single-forward vs TTA PSNR delta. Does NOT write CSV.
  --mode submit  : run sanity first; only if delta > 0 do full 1280-block
                   benchmark + write submission CSV. Otherwise abort.
"""
import os
import sys
import time
import base64
import datetime
import argparse
from pathlib import Path

PROJECT = Path('/home/luluboy/projects/vrdl_final').resolve()

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from tqdm import tqdm
import pandas as pd

from basicsr.models.archs.NAFNet_arch import NAFNet
from basicsr.models.archs.local_arch import Local_Base


class NAFNetLocal(Local_Base, NAFNet):
    """NAFNet + Test-time Local Converter (TLC). Identical to Phase 1."""

    def __init__(self, *args, train_size=(1, 3, 256, 256), fast_imp=False, **kwargs):
        Local_Base.__init__(self)
        NAFNet.__init__(self, *args, **kwargs)
        N, C, H, W = train_size
        base_size = (int(H * 1.5), int(W * 1.5))
        self.eval()
        self.convert(base_size=base_size, train_size=train_size, fast_imp=fast_imp)


# ------------------------------- args -----------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['test', 'sanity', 'submit'], default='sanity',
                   help='test: transform unit test only; '
                        'sanity: stride-by-image val PSNR with vs without TTA; '
                        'submit: sanity then (if delta>0) full benchmark + CSV.')
    p.add_argument('--ensemble', choices=['x1', 'x2', 'x4_rot', 'x8'], default='x2',
                   help='Which TTA variant to apply. '
                        'x1=identity only (no TTA); '
                        'x2=identity + 180-rot (no H/W swap); '
                        'x4_rot=4 rotations; '
                        'x8=full D4 (orig Phase 2, EMPIRICALLY REGRESSES on this ckpt).')
    p.add_argument('--weights', default=str(PROJECT / 'weights' / 'NAFNet-SIDD-width64.pth'))
    p.add_argument('--benchmark', default=str(PROJECT / 'data' / 'BenchmarkNoisyBlocksSrgb.mat'))
    p.add_argument('--val-noisy', default=str(PROJECT / 'data' / 'ValidationNoisyBlocksSrgb.mat'))
    p.add_argument('--val-gt', default=str(PROJECT / 'data' / 'ValidationGtBlocksSrgb.mat'))
    p.add_argument('--out-csv', default=str(PROJECT / 'submissions' / 'SubmitSrgb_phase2_tta8.csv'))
    p.add_argument('--log-csv', default=str(PROJECT / 'submissions' / 'log.csv'))
    p.add_argument('--runtime-log', default=str(PROJECT / 'logs' / 'phase2_runtime.txt'))
    p.add_argument('--sanity-images', type=int, default=10,
                   help='Number of validation IMAGES to stride across for sanity. '
                        'Each image contributes one block per round. Total blocks = '
                        'sanity-images * sanity-blocks-per-image.')
    p.add_argument('--sanity-blocks-per-image', type=int, default=4,
                   help='Number of blocks per image for sanity. Default 4 -> 40-block '
                        'total at 10 images, ~30 s on 5090.')
    p.add_argument('--force-submit', action='store_true',
                   help='Allow --mode submit even when sanity shows negative delta. '
                        'DO NOT USE unless you know what you are doing.')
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


# --------------------------------- TTA ---------------------------------------
def _ensemble_variants(name):
    """Return list of (fwd, inv) callables for the named ensemble."""
    def _ident_pair():
        return (lambda x: x, lambda y: y)

    def _rot_pair(k):
        return (lambda x: torch.rot90(x, k, dims=(-2, -1)),
                lambda y: torch.rot90(y, -k, dims=(-2, -1)))

    def _rot_flip_pair(k):
        def fwd(x):
            t = torch.rot90(x, k, dims=(-2, -1))
            return torch.flip(t, dims=(-1,))
        def inv(y):
            y = torch.flip(y, dims=(-1,))
            return torch.rot90(y, -k, dims=(-2, -1))
        return (fwd, inv)

    if name == 'x1':
        return [_ident_pair()]
    if name == 'x2':
        # Identity + 180-degree rotation (no H/W axis swap, no flip ambiguity).
        return [_ident_pair(), _rot_pair(2)]
    if name == 'x4_rot':
        return [_rot_pair(k) for k in range(4)]
    if name == 'x8':
        # 4 rotations x 2 flips = full dihedral D4 ensemble.
        pairs = []
        for k in range(4):
            pairs.append(_rot_pair(k))
            pairs.append(_rot_flip_pair(k))
        return pairs
    raise ValueError(f'Unknown ensemble: {name}')


@torch.no_grad()
def self_ensemble(model, x_uint8, ensemble='x8'):
    """Geometric self-ensemble TTA.

    Args:
        x_uint8: torch.Tensor shape [1,3,H,W], dtype=uint8, on CUDA.
        ensemble: one of 'x1', 'x2', 'x4_rot', 'x8'.
    Returns:
        torch.Tensor shape [1,3,H,W], dtype=uint8, on the same device.

    Forwards run in fp32 (no autocast). Outputs are inverse-transformed back
    to the original orientation and averaged in float64. Clamp/round/quantize
    is done ONCE at the very end.
    """
    pairs = _ensemble_variants(ensemble)
    x = x_uint8.float().div(255.0)
    accum = torch.zeros_like(x, dtype=torch.float64)
    for fwd, inv in pairs:
        t = fwd(x)
        y = model(t)
        y = inv(y)
        accum += y.double()
    avg = accum / float(len(pairs))
    avg = avg.clamp_(0.0, 1.0).mul_(255.0).round_()
    return avg.to(torch.uint8)


@torch.no_grad()
def denoise_block_tta(model, block_uint8_hwc, ensemble='x8'):
    """(H,W,3) uint8 numpy -> (H,W,3) uint8 numpy via TTA."""
    # HWC uint8 -> 1xCxHxW uint8 on CUDA
    x = torch.from_numpy(block_uint8_hwc).permute(2, 0, 1).contiguous()
    x = x.unsqueeze(0)
    if torch.cuda.is_available():
        x = x.cuda(non_blocking=True)
    y = self_ensemble(model, x, ensemble=ensemble)
    y = y.squeeze(0).permute(1, 2, 0).contiguous()
    return y.cpu().numpy()


@torch.no_grad()
def denoise_block_single(model, block_uint8_hwc):
    """(H,W,3) uint8 numpy -> (H,W,3) uint8 numpy via single fp32 forward.
    Used only inside --mode sanity to compute the Phase-1 reference PSNR on
    exactly the same blocks (no AMP, so the comparison is apples-to-apples
    for the TTA accumulation pipeline)."""
    x = torch.from_numpy(block_uint8_hwc).permute(2, 0, 1).contiguous().float().div_(255.0)
    x = x.unsqueeze(0)
    if torch.cuda.is_available():
        x = x.cuda(non_blocking=True)
    y = model(x)
    y = y.clamp_(0.0, 1.0).mul_(255.0).round_()
    y = y.squeeze(0).permute(1, 2, 0).contiguous()
    return y.to(torch.uint8).cpu().numpy()


def compute_psnr_uint8(a, b):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse <= 0:
        return float('inf')
    return 10.0 * np.log10((255.0 ** 2) / mse)


# ------------------------- transform unit test --------------------------------
def transform_self_inverse_test():
    """Verify that for every (k, flip) in {0..3} x {F,T}, the inverse pipeline
    used in self_ensemble_x8 exactly recovers the original tensor.

    Catches: swapping rot90(k) <-> rot90(-k), wrong dims, wrong order of inverse,
    using flip dim -2 instead of -1, etc.
    """
    # Use a tensor where every spatial coordinate is unique. We use a small
    # 1x3x8x8 tensor so any miswiring is glaring. arange ensures uniqueness.
    torch.manual_seed(0)
    H, W = 8, 8
    x = torch.arange(1 * 3 * H * W, dtype=torch.float32).reshape(1, 3, H, W)

    all_ok = True
    n_checked = 0
    for k in range(4):
        for flip in (False, True):
            t = torch.rot90(x, k, dims=(-2, -1))
            if flip:
                t = torch.flip(t, dims=(-1,))
            # Inverse: undo flip first, then undo rotation
            y = t
            if flip:
                y = torch.flip(y, dims=(-1,))
            y = torch.rot90(y, -k, dims=(-2, -1))
            ok = torch.equal(y, x)  # integer-valued floats; exact equality fine
            n_checked += 1
            if not ok:
                all_ok = False
                # Show the first failure in detail
                diff = (y - x).abs().sum().item()
                print(f'  FAIL (k={k}, flip={flip}): abs-diff sum = {diff}')

    # Also verify the 8 transforms are distinct (they should be: the dihedral
    # group D4 has 8 unique elements when applied to a generic image).
    seen = set()
    for k in range(4):
        for flip in (False, True):
            t = torch.rot90(x, k, dims=(-2, -1))
            if flip:
                t = torch.flip(t, dims=(-1,))
            seen.add(tuple(t.flatten().tolist()))
    if len(seen) != 8:
        all_ok = False
        print(f'  FAIL: expected 8 distinct transforms, got {len(seen)}')
    if all_ok:
        print(f'Transform self-inverse check: PASS ({n_checked} variants, 8 distinct)')
    else:
        print('Transform self-inverse check: FAIL')
    return all_ok


# --------------------------------- main --------------------------------------
def run_test_mode():
    ok = transform_self_inverse_test()
    sys.exit(0 if ok else 1)


def _stride_by_image_indices(n_images, blocks_per_image, total_blocks=40, total_per_image=32):
    """Yield (i_img, j_block) pairs that stride across n_images first, taking
    blocks_per_image blocks from each.

    This avoids the bug where sampling 32 blocks starting from (0,0) walks
    through image 0 only and never sees other images. Strided sampling gives
    a representative sample even at small n.

    Args:
        n_images: how many images to use (clamped to total_blocks).
        blocks_per_image: how many blocks from each image (clamped to total_per_image).
    Yields:
        (i_img, j_block) tuples.
    """
    n_images = min(n_images, total_blocks)
    blocks_per_image = min(blocks_per_image, total_per_image)
    # Round-robin: round r, image i -> block r within image i (so all r=0 first).
    for r in range(blocks_per_image):
        for i in range(n_images):
            yield (i, r)


def run_sanity_mode(args):
    # Always run the transform test first; abort if it fails.
    if not transform_self_inverse_test():
        print('[sanity] Aborting because transform self-inverse test failed.', flush=True)
        sys.exit(1)

    model = build_model(args.weights)

    print('[sanity] Loading validation .mat files ...', flush=True)
    val_noisy = sio.loadmat(args.val_noisy)['ValidationNoisyBlocksSrgb']
    val_gt = sio.loadmat(args.val_gt)['ValidationGtBlocksSrgb']
    assert val_noisy.shape == val_gt.shape == (40, 32, 256, 256, 3)
    print(f'[sanity] shapes={val_noisy.shape} dtype={val_noisy.dtype}', flush=True)

    # Stride by image (not by block) so even small samples are representative.
    idxs = list(_stride_by_image_indices(args.sanity_images,
                                         args.sanity_blocks_per_image))
    n = len(idxs)
    psnrs_p1 = []
    psnrs_p2 = []
    psnrs_noisy = []
    per_img_p1 = {}
    per_img_p2 = {}
    print(f'[sanity] Running {n} blocks (stride-by-image: '
          f'{args.sanity_images} images x {args.sanity_blocks_per_image} blocks): '
          f'single-forward vs {args.ensemble} TTA ...', flush=True)
    pbar = tqdm(total=n, desc=f'[sanity {args.ensemble}]', mininterval=1.0)
    for i_img, j in idxs:
        noisy = val_noisy[i_img, j]
        gt = val_gt[i_img, j]
        out_p1 = denoise_block_single(model, noisy)
        out_p2 = denoise_block_tta(model, noisy, ensemble=args.ensemble)
        p1 = compute_psnr_uint8(out_p1, gt)
        p2 = compute_psnr_uint8(out_p2, gt)
        psnrs_p1.append(p1)
        psnrs_p2.append(p2)
        psnrs_noisy.append(compute_psnr_uint8(noisy, gt))
        per_img_p1.setdefault(i_img, []).append(p1)
        per_img_p2.setdefault(i_img, []).append(p2)
        pbar.update(1)
    pbar.close()

    p1_mean = float(np.mean(psnrs_p1))
    p2_mean = float(np.mean(psnrs_p2))
    noisy_mean = float(np.mean(psnrs_noisy))
    delta = p2_mean - p1_mean
    print('', flush=True)
    print(f'Noisy baseline                {n}-block val PSNR: {noisy_mean:.3f} dB', flush=True)
    print(f'Single-forward (Phase 1 path) {n}-block val PSNR: {p1_mean:.3f} dB', flush=True)
    print(f'TTA "{args.ensemble}"                   {n}-block val PSNR: {p2_mean:.3f} dB', flush=True)
    print(f'Delta (TTA - single):                              {delta:+.3f} dB', flush=True)
    # Per-image breakdown helps see if delta is driven by one outlier image.
    print('\nPer-image PSNR (single | TTA | delta):', flush=True)
    helped = 0
    hurt = 0
    EPS = 0.005  # +/- 5 mdB counts as "no change"
    for i_img in sorted(per_img_p1.keys()):
        s = float(np.mean(per_img_p1[i_img]))
        e = float(np.mean(per_img_p2[i_img]))
        d = e - s
        if d < -EPS:
            flag = ' <-- TTA hurts'
        elif d > EPS:
            flag = ' <-- TTA helps'
        else:
            flag = ''
        print(f'  img[{i_img:2d}] ({len(per_img_p1[i_img])} blks): '
              f'{s:.3f} | {e:.3f} | {d:+.3f}{flag}', flush=True)
        if d > EPS: helped += 1
        elif d < -EPS: hurt += 1
    print(f'\nTTA helped on {helped}/{len(per_img_p1)} images, hurt on {hurt}/{len(per_img_p1)}.',
          flush=True)
    if delta < 0:
        print(f'[sanity] WARNING: delta {delta:+.3f} dB is NEGATIVE. '
              f'TTA "{args.ensemble}" regresses on this validation sample. '
              f'Do NOT submit unless you can find a TTA variant with delta > 0.',
              flush=True)
    elif delta < 0.05:
        print(f'[sanity] WARNING: delta {delta:+.3f} dB < 0.05 dB. '
              f'Borderline; risk of regression on Kaggle (val-Kaggle gap is '
              f'typically ~0.5-1.0 dB worse than val).', flush=True)
    else:
        print(f'[sanity] OK: delta {delta:+.3f} dB > 0. '
              f'Likely to maintain or improve Kaggle score.', flush=True)
    return p1_mean, p2_mean, delta


def run_submit_mode(args):
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.runtime_log).parent.mkdir(parents=True, exist_ok=True)

    # Run the transform test once before doing 5 minutes of work.
    if not transform_self_inverse_test():
        print('[submit] Aborting because transform self-inverse test failed.', flush=True)
        sys.exit(1)

    # CRITICAL: stride-by-image val sanity *first* before spending 5 min on
    # benchmark inference. We will reload the model below to keep this clean.
    print('[submit] Running stride-by-image val sanity to confirm TTA delta > 0 ...',
          flush=True)
    p1_mean, p2_mean, delta = run_sanity_mode(args)
    if delta < 0 and not args.force_submit:
        print(f'[submit] ABORT: sanity delta {delta:+.3f} dB is NEGATIVE for '
              f'ensemble "{args.ensemble}". Submitting would likely *worsen* the '
              f'Kaggle score. Use --force-submit to override, or try a different '
              f'--ensemble.', flush=True)
        sys.exit(3)
    val_psnr_sanity = p2_mean

    # Sanity already built a model; we need a fresh handle on it since
    # run_sanity_mode dropped its reference. Just build again - takes ~3 s.
    model = build_model(args.weights)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f'[bench] Loading {args.benchmark} ...', flush=True)
    bench = sio.loadmat(args.benchmark)['BenchmarkNoisyBlocksSrgb']
    assert bench.shape == (40, 32, 256, 256, 3) and bench.dtype == np.uint8
    print(f'[bench] shape={bench.shape}', flush=True)

    n_imgs, n_blocks = bench.shape[0], bench.shape[1]
    output_blocks_b64 = []
    t0 = time.time()
    pbar = tqdm(total=n_imgs * n_blocks, desc=f'[bench {args.ensemble}]', mininterval=1.0)
    for i in range(n_imgs):
        for j in range(n_blocks):
            in_block = bench[i, j, :, :, :]
            out_block = denoise_block_tta(model, in_block, ensemble=args.ensemble)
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
    print(f'[bench] Done. {n_total} blocks in {elapsed:.1f} s '
          f'({elapsed/n_total*1000:.1f} ms/block, {args.ensemble} TTA)', flush=True)
    assert n_total == 1280, f'Expected 1280 blocks, got {n_total}'

    # --- Write submission CSV (identical column names + format to Phase 1) ----
    df = pd.DataFrame()
    df['ID'] = np.arange(n_total)
    df['BLOCK'] = output_blocks_b64
    df.to_csv(args.out_csv, index=False)
    out_size = os.path.getsize(args.out_csv)
    print(f'[submit] Wrote {args.out_csv} '
          f'({out_size/1e6:.1f} MB, {n_total+1} lines incl. header)', flush=True)

    # --- runtime log ---------------------------------------------------------
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    with open(args.runtime_log, 'w') as f:
        f.write(f'phase2_{args.ensemble} NAFNet-width64+TLC+{args.ensemble} self-ensemble\n')
        f.write(f'timestamp_utc: {datetime.datetime.utcnow().isoformat()}Z\n')
        f.write(f'device: {device_name}\n')
        f.write(f'torch: {torch.__version__}\n')
        f.write(f'ensemble: {args.ensemble}\n')
        f.write(f'val_sanity_psnr_tta: {val_psnr_sanity}\n')
        f.write(f'val_sanity_psnr_single: {p1_mean}\n')
        f.write(f'val_sanity_delta: {delta:+.4f}\n')
        f.write(f'benchmark_elapsed_sec: {elapsed:.2f}\n')
        f.write(f'blocks_per_sec: {n_total/elapsed:.2f}\n')
        f.write(f'out_csv: {args.out_csv}\n')
        f.write(f'out_csv_bytes: {out_size}\n')
    print(f'[log] Wrote runtime log to {args.runtime_log}', flush=True)

    # --- append to log.csv (same schema as Phase 1) --------------------------
    # Project an *expected* Kaggle PSNR by applying the empirical
    # val->Kaggle gap observed on Phase 1 (40.3677 Kaggle - 41.072 val_subset = -0.7 dB).
    expected_kaggle = val_psnr_sanity - 0.7
    log_row = {
        'timestamp': datetime.datetime.utcnow().isoformat() + 'Z',
        'phase': f'phase2_{args.ensemble}',
        'config': f'NAFNet-w64+TLC+TTA_{args.ensemble} sanity_delta={delta:+.3f}',
        'val_psnr': val_psnr_sanity,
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
    print(f'[log] Appended to {args.log_csv}', flush=True)

    print('[done] Phase 2 complete.', flush=True)


def main():
    args = parse_args()
    print(f'[env] torch={torch.__version__} cuda_available={torch.cuda.is_available()}', flush=True)
    if torch.cuda.is_available():
        print(f'[env] device={torch.cuda.get_device_name(0)} '
              f'capability={torch.cuda.get_device_capability(0)}', flush=True)
    print(f'[env] mode={args.mode}', flush=True)

    if args.mode == 'test':
        run_test_mode()
    elif args.mode == 'sanity':
        run_sanity_mode(args)
    elif args.mode == 'submit':
        run_submit_mode(args)


if __name__ == '__main__':
    main()
