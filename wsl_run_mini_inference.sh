#!/usr/bin/env bash
# 用 mini 交集帧 + 真实权重跑一次 MapTRv2 推理，输出检测结果数量
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=$PWD:$PYTHONPATH

echo "=== run mini inference ==="
python - <<'PY' 2>&1 | tail -50
import torch, importlib, os
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from projects.mmdet3d_plugin.datasets.builder import build_dataloader

cfg = Config.fromfile('projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
# plugin import
if hasattr(cfg,'plugin') and cfg.plugin:
    plugin_dir = cfg.get('plugin_dir', None)
    md = os.path.dirname(plugin_dir if plugin_dir else 'projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
    parts = md.strip('/').split('/')
    mp = parts[0]
    for m in parts[1:]: mp = mp + '.' + m
    importlib.import_module(mp)

# 改测试集指向 mini pkl，去掉 map_ann_file
tp = cfg.data.test
tp['ann_file'] = 'data/nuscenes/nuscenes_map_infos_temporal_mini.pkl'
tp.pop('map_ann_file', None)
tp['test_mode'] = True
tp.pop('samples_per_gpu', None)

dataset = build_dataset(tp)
# 关键：不设 is_vis_on_test，prepare_test_data 不调用 vectormap_pipeline → 无需地图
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

# 跑前 3 帧
count = 0
with torch.no_grad():
    for i, data in enumerate(loader):
        if i >= 3: break
        result = model(return_loss=False, rescale=True, **data)
        # MapTRv2 输出 per-sample 的 det 结果
        n_det = 0
        if isinstance(result, list) and len(result) > 0:
            r0 = result[0]
            if isinstance(r0, dict):
                for k,v in r0.items():
                    try:
                        n = len(v)
                    except TypeError:
                        n = 1
                    print(f'  frame {i} key={k} n={n}')
                    if isinstance(v, (list,tuple)): n_det = max(n_det, n)
            else:
                print(f'  frame {i} result type={type(r0).__name__}')
        print(f'[OK] frame {i} inference done')
        count += 1
print(f'[DONE] ran {count} frames with REAL checkpoint on mini data')
PY
echo "=== END ==="
