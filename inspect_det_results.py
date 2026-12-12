import torch, importlib, os
_orig_inv = torch.inverse
def _cpu_inverse(x):
    return _orig_inv(x.cpu()).to(x.device) if x.is_cuda else _orig_inv(x)
torch.inverse = _cpu_inverse

from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from projects.mmdet3d_plugin.datasets.builder import build_dataloader

cfg = Config.fromfile('projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
if hasattr(cfg,'plugin') and cfg.plugin:
    pd = cfg.get('plugin_dir', None)
    md = os.path.dirname(pd if pd else 'projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py')
    parts = md.strip('/').split('/'); mp = parts[0]
    for m in parts[1:]: mp += '.' + m
    importlib.import_module(mp)

tp = cfg.data.test
tp['ann_file'] = 'data/nuscenes/nuscenes_map_infos_temporal_mini.pkl'
tp.pop('map_ann_file', None); tp['test_mode'] = True; tp.pop('samples_per_gpu', None)
ds = build_dataset(tp); ds.is_vis_on_test = False
loader = build_dataloader(ds, samples_per_gpu=1, workers_per_gpu=0, dist=False,
                          shuffle=False, nonshuffler_sampler=cfg.data.nonshuffler_sampler)
cfg.model.pretrained = None; cfg.model.train_cfg = None
model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
load_checkpoint(model, '/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth', map_location='cpu')
model = MMDataParallel(model.cuda(), device_ids=[0]); model.eval()

classes = ['divider', 'ped_crossing', 'boundary', 'centerline']
with torch.no_grad():
    for i, data in enumerate(loader):
        if i >= 3: break
        res = model(return_loss=False, rescale=True, **data)[0]
        pb = res['pts_bbox']
        print(f"=== frame {i} ===")
        print("  keys:", list(pb.keys()))
        for k in ['scores_3d','labels_3d','pts_3d']:
            if k in pb:
                v = pb[k]
                print(f"  {k}: shape={getattr(v,'shape','?')}")
        if 'scores_3d' in pb:
            sc = pb['scores_3d']
            print(f"  score range: {float(sc.min()):.3f} ~ {float(sc.max()):.3f}")
        if 'labels_3d' in pb:
            lb = pb['labels_3d']
            uniq = torch.unique(lb)
            cnt = {classes[int(c)] if int(c)<len(classes) else str(int(c)): int((lb==c).sum()) for c in uniq}
            print(f"  predicted classes: {cnt}")
print("=== INSPECT DONE ===")
