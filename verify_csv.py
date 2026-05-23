#!/usr/bin/env python3
"""Verify the submission CSV is well-formed."""
import base64
import sys
import numpy as np
import pandas as pd

CSV = '/home/luluboy/projects/vrdl_final/submissions/SubmitSrgb_phase1_baseline.csv'
df = pd.read_csv(CSV)
print(f'rows: {len(df)}')
print(f'columns: {list(df.columns)}')
print(f'ID range: {df["ID"].min()}..{df["ID"].max()}')
print(f'ID dtype: {df["ID"].dtype}')

# Decode first / middle / last block and check shape+dtype
def decode(s):
    raw = base64.b64decode(s)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(256, 256, 3)
    return arr

for idx in [0, 1, 640, 1278, 1279]:
    s = df.loc[idx, 'BLOCK']
    arr = decode(s)
    print(f'  row {idx}: ID={df.loc[idx,"ID"]} block.shape={arr.shape} dtype={arr.dtype} min={arr.min()} max={arr.max()} mean={arr.mean():.1f}')

# Confirm IDs are 0..1279 contiguous
assert list(df['ID']) == list(range(1280)), 'ID column is not 0..1279 contiguous!'
print('IDs are 0..1279 contiguous: OK')

# Length of each base64 string should be the same (256*256*3 bytes = 196608 -> b64 chars = 262144)
lens = df['BLOCK'].str.len().unique()
print(f'BLOCK string length(s): {lens}')
assert len(lens) == 1 and lens[0] == 262144, f'unexpected base64 lengths: {lens}'
print('All BLOCK strings have correct length (262144 chars): OK')

# Recover and re-encode one block to confirm round-trip exact match
test_idx = 7
recovered = decode(df.loc[test_idx, 'BLOCK'])
re_b64 = base64.b64encode(recovered.tobytes()).decode('utf-8')
assert re_b64 == df.loc[test_idx, 'BLOCK'], 'round-trip mismatch'
print('Base64 round-trip exact: OK')

print('\nCSV PASSES ALL CHECKS')
