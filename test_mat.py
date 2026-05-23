import scipy.io as sio
import numpy as np
for name in ['BenchmarkNoisyBlocksSrgb', 'ValidationNoisyBlocksSrgb', 'ValidationGtBlocksSrgb']:
    fp = f'/home/luluboy/projects/vrdl_final/data/{name}.mat'
    try:
        d = sio.loadmat(fp)
        keys = [k for k in d.keys() if not k.startswith('__')]
        print(f'{name}: keys={keys}')
        for k in keys:
            arr = d[k]
            print(f'  {k}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min()}, max={arr.max()}')
    except NotImplementedError as e:
        print(f'{name}: not v5, need h5py:', e)
    except Exception as e:
        print(f'{name} ERROR:', type(e).__name__, e)
