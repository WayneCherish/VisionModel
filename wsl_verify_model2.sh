#!/usr/bin/env bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=$PWD:$PYTHONPATH

echo "=== build MapTRv2 model WITH plugin import ==="
python - <<'PY' 2>&1 | tail -30
import torch, importlib, os
from mmcv import Config
from mmdet3d.models import build_model

cfg = Config.fromfile('projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
print('plugin:', cfg.get('plugin'), 'plugin_dir:', cfg.get('plugin_dir'))

# official plugin import logic
if hasattr(cfg, 'plugin') and cfg.plugin:
    plugin_dir = cfg.get('plugin_dir', None)
    module_dir = os.path.dirname(plugin_dir if plugin_dir else 'projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
    parts = module_dir.strip('/').split('/')
    module_path = parts[0]
    for m in parts[1:]:
        module_path = module_path + '.' + m
    print('importing plugin module:', module_path)
    importlib.import_module(module_path)

cfg.model.pretrained = None
cfg.model.train_cfg = None
model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
model = model.cuda()
model.eval()
n_params = sum(p.numel() for p in model.parameters())
print('[OK] model built:', type(model).__name__)
print('[INFO] parameters: %.1fM' % (n_params / 1e6))
print('[INFO] GPU memory allocated: %.2f GB' % (torch.cuda.memory_allocated() / 1e9))
PY
echo "=== DONE ==="
