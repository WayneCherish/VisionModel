#!/usr/bin/env bash
# mini 真实推理（修复 torch.inverse CUDA/cuSOLVER 不兼容：小矩阵走 CPU）
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=$PWD:$PYTHONPATH

echo "=== run mini inference (inverse->CPU patch) ==="
python - <<'PY' 2>&1 | tail -45
import torch, importlib, os
# 关键 patch：cuSOLVER 与驱动不兼容，4x4 小矩阵 inverse 走 CPU
_orig_inv = torch.inverse
def _cpu_inverse(input):
    if input.is_cuda:
        return _orig_inv(input.cpu()).to(input.device)
    return _orig_inv(input)
torch.inverse = _cpu_inverse
print("[patch] torch.inverse -> CPU fallback (small matrices)")

from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from projects.mmdet3d_plugin.datasets.builder import build_dataloader

cfg = Config.fromfile('projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
if hasattr(cfg,'plugin') and cfg.plugin:
    plugin_dir = cfg.get('plugin_dir', None)
    md = os.path.dirname(plugin_dir if plugin_dir else 'projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
    parts = md.strip('/').split('/')
    mp = parts[0]
    for m in parts[1:]: mp = mp + '.' + m
    importlib.import_module(mp)

tp = cfg.data.test
tp['ann_file'] = 'data/nuscenes/nuscenes_map_infos_temporal_mini.pkl'
tp.pop('map_ann_file', None)
tp['test_mode'] = True
tp.pop('samples_per_gpu', None)

dataset = build_dataset(tp)
dataset.is_vis_on_test = False
print('[INFO] mini test dataset size:', len(dataset))
loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0,
                          dist=False, shuffle=False,
                          nonshuffler_sampler=cfg.data.nonshuffler_sampler)

cfg.model.pretrained = None
cfg.model.train_cfg = None
model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
load_checkpoint(model, '/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth', map_location='cpu')
model = MMDataParallel(model.cuda(), device_ids=[0])
model.eval()
print('[OK] model + checkpoint ready')

count = 0
with torch.no_grad():
    for i, data in enumerate(loader):
        if i >= 3: break
        result = model(return_loss=False, rescale=True, **data)
        # 结果结构: result[0]['pts_bbox'] = {boxes_3d, scores_3d, labels_3d, pts_3d}
        # 之前的 bug: 只统计 list/tuple 类型 -> pts_bbox 是 dict，故误报 det_groups=0
        r0 = result[0] if isinstance(result, list) and len(result) > 0 else None
        pb = r0.get('pts_bbox', r0) if isinstance(r0, dict) else None
        if isinstance(pb, dict) and 'scores_3d' in pb:
            sc = pb['scores_3d']
            lb = pb['labels_3d']
            n_det = int(sc.numel())
            cls_names = ['divider','ped_crossing','boundary','centerline']
            if n_det:
                cnt = {cls_names[int(c)] if int(c) < len(cls_names) else str(int(c)):
                       int((lb == c).sum()) for c in torch.unique(lb)}
                print(f'  frame {i}: dets={n_det}, score {float(sc.min()):.3f}~{float(sc.max()):.3f}, classes={cnt}')
            else:
                print(f'  frame {i}: dets=0 (no map element above threshold)')
        else:
            print(f'  frame {i}: unexpected result type={type(r0).__name__}')
        print(f'[OK] frame {i} inference done')
        count += 1
print(f'[DONE] ran {count} frames with REAL checkpoint on mini data')
PY
echo "=== END ==="
