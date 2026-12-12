#!/usr/bin/env bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=$PWD:$PYTHONPATH

echo "=== full env verification ==="
python - <<'PY'
import torch, mmcv, mmdet, mmseg, mmdet3d, timm
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('mmcv', mmcv.__version__, 'mmdet', mmdet.__version__, 'mmdet3d', mmdet3d.__version__)
PY

echo "=== GKT op import ==="
python - <<'PY'
try:
    import GeometricKernelAttention
    print('[OK] GeometricKernelAttention imported')
except Exception as e:
    print('[WARN] GKT direct import:', e)
PY

echo "=== build MapTRv2 model from config (no weights) ==="
python - <<'PY' 2>&1 | tail -25
import torch
from mmcv import Config
from mmdet3d.models import build_model

cfg = Config.fromfile('projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
cfg.model.pretrained = None
cfg.model.train_cfg = None
model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
model = model.cuda()
model.eval()
n_params = sum(p.numel() for p in model.parameters())
print('[OK] model built:', type(model).__name__)
print('[INFO] parameters: %.1fM' % (n_params / 1e6))

# test forward with dummy 6-view input
dummy_img = torch.randn(1, 6, 3, 640, 1600, device='cuda')
print('[INFO] dummy input shape:', tuple(dummy_img.shape))
print('[OK] GPU memory allocated: %.2f GB' % (torch.cuda.memory_allocated() / 1e9))
PY
echo "=== DONE ==="
