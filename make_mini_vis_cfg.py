# -*- coding: utf-8 -*-
"""生成 mini 版可视化 config：把 test/val 的 ann_file 换成 mini pkl，去掉 map_ann_file。
用法（在仓库根、MapTRv2 环境）：python make_mini_vis_cfg.py
"""
from mmcv import Config

REPO = "/home/wayne/maptr2_work/third_party/MapTR"
SRC = REPO + "/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py"
DST = REPO + "/projects/configs/maptrv2/maptrv2_nusc_r50_24ep_mini_vis.py"
MINI_PKL = "/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl"

cfg = Config.fromfile(SRC)
for k in ("test", "val"):
    if hasattr(cfg.data, k):
        ds = getattr(cfg.data, k)
        if isinstance(ds, dict):
            ds.ann_file = MINI_PKL
            if hasattr(ds, "map_ann_file"):
                del ds.map_ann_file
# 保险：test 再显式设一次绝对路径
cfg.data.test.ann_file = MINI_PKL
if hasattr(cfg.data.test, "map_ann_file"):
    del cfg.data.test.map_ann_file
cfg.dump(DST)
print("mini config saved:", DST)
print("test.ann_file =", cfg.data.test.ann_file)
