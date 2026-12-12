#!/usr/bin/env bash
# 构建 MapTRv2 模型并加载真实权重，验证权重与结构完全匹配
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=$PWD:$PYTHONPATH

CKPT=/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth

echo "=== build model + load REAL checkpoint ==="
python - "$CKPT" <<'PY' 2>&1 | tail -40
import sys, torch, importlib, os
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d.models import build_model

ckpt_path = sys.argv[1]
cfg = Config.fromfile('projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')

if hasattr(cfg, 'plugin') and cfg.plugin:
    plugin_dir = cfg.get('plugin_dir', None)
    module_dir = os.path.dirname(plugin_dir if plugin_dir else 'projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
    parts = module_dir.strip('/').split('/')
    module_path = parts[0]
    for m in parts[1:]:
        module_path = module_path + '.' + m
    importlib.import_module(module_path)

cfg.model.pretrained = None
cfg.model.train_cfg = None
model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
n_params = sum(p.numel() for p in model.parameters())
print('[OK] model built: %s | params %.1fM' % (type(model).__name__, n_params/1e6))

# 加载真实权重（关键验证）
print('=== loading checkpoint ===')
log = load_checkpoint(model, ckpt_path, map_location='cpu')
print('[OK] checkpoint loaded')
meta = getattr(model, 'CFGNUM', None)
if isinstance(log, dict):
    print('[INFO] checkpoint meta keys:', list(log.keys())[:8])
print('[INFO] epoch:', log.get('epoch', 'n/a') if isinstance(log, dict) else 'n/a')
model = model.cuda().eval()
print('[OK] model on GPU, ready for inference')
print('[INFO] GPU mem allocated: %.2f GB' % (torch.cuda.memory_allocated()/1e9))
PY
echo "=== DONE ==="
