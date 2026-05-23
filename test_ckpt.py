import torch
ckpt = torch.load('/home/luluboy/projects/vrdl_final/weights/NAFNet-SIDD-width64.pth', map_location='cpu', weights_only=False)
print('top-level keys:', list(ckpt.keys()) if isinstance(ckpt, dict) else 'state_dict (direct)')
if isinstance(ckpt, dict):
    for k in ckpt.keys():
        v = ckpt[k]
        if hasattr(v, 'keys') and not torch.is_tensor(v):
            print(f'  {k}: dict with {len(v)} entries, sample keys: {list(v.keys())[:3]}')
        else:
            print(f'  {k}: {type(v).__name__}')
