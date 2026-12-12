#!/usr/bin/env bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
echo "=== core package verification ==="
python - <<'PY'
import sys
mods = ['torch', 'torchvision', 'mmcv', 'mmdet', 'mmseg', 'timm', 'shapely', 'numpy', 'cv2']
for m in mods:
    try:
        mod = __import__(m)
        v = getattr(mod, '__version__', '?')
        print(f'[OK] {m} {v}')
    except Exception as e:
        print(f'[FAIL] {m}: {e}')
import torch
print('[INFO] torch cuda:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('[INFO] gpu:', torch.cuda.get_device_name(0))
    print('[INFO] gpu memory:', torch.cuda.get_device_properties(0).total_memory / 1e9, 'GB')
# test a real CUDA tensor op
x = torch.randn(1000, 1000, device='cuda')
y = (x @ x).sum().item()
print('[OK] CUDA matmul test:', round(y, 2))
PY
echo "=== Config parse test (MapTRv2 config) ==="
cd /home/wayne/maptr2_work/third_party/MapTR
PYTHONPATH=$PWD python - <<'PY' 2>&1 | tail -20
from mmcv import Config
cfg = Config.fromfile('projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
print('[OK] config parsed')
print('  model type:', cfg.model.type)
print('  dataset type:', cfg.data.train.type)
print('  classes:', cfg.class_names)
PY
echo "=== DONE ==="
