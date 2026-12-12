#!/bin/bash
# 让 7.1 官方可视化脚本在 mini 数据上跑通（绕开 val pkl 缺失）
REPO=/home/wayne/maptr2_work/third_party/MapTR
cd "$REPO"
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
export PYTHONPATH="$REPO"

# 生成 mini 版可视化配置：改 ann_file、去 map_ann_file、指向 mini pkl
MINI_CFG="$REPO/projects/configs/maptrv2/maptrv2_nusc_r50_24ep_mini_vis.py"
python - "$MINI_CFG" <<'PYEOF'
import sys
from mmcv import Config
src = "/home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py"
cfg = Config.fromfile(src)
# test 与 val 都改用 mini pkl
for k in ["test", "val"]:
    if hasattr(cfg.data, k):
        ds = getattr(cfg.data, k)
        if isinstance(ds, dict):
            ds.ann_file = "data/nuscenes/nuscenes_map_infos_temporal_mini.pkl"
            if hasattr(ds, "map_ann_file"):
                del ds.map_ann_file
# 用绝对路径的 ann_file 更稳
cfg.data.test.ann_file = "/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl"
if hasattr(cfg.data.test, "map_ann_file"):
    del cfg.data.test.map_ann_file
cfg.dump(sys.argv[1])
print("mini config saved:", sys.argv[1])
PYEOF

echo "=== 确认 mini cfg 的 ann_file ==="
grep -nE "ann_file|map_ann_file" "$MINI_CFG" | tail -8

echo ""
echo "=== 跑 7.1 mini 版（timeout 240s，前 2 帧）==="
timeout 240 python tools/maptrv2/nusc_vis_pred.py \
  "$MINI_CFG" \
  /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --show-dir /home/wayne/maptr2_work/outputs/vis_pred_mini \
  --score-thresh 0.3 2>&1 | tail -30
echo "=== done ==="
echo "=== 输出目录 ==="
find /home/wayne/maptr2_work/outputs/vis_pred_mini -maxdepth 2 -type f 2>/dev/null | head -15
