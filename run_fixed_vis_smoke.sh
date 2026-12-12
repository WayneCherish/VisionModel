#!/bin/bash
# 实际启动 7.1 修正命令，确认路径阶段已通过
REPO=/home/wayne/maptr2_work/third_party/MapTR
cd "$REPO"
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
export PYTHONPATH="$PWD:$PYTHONPATH"

echo "=== CMD: $(pwd) ==="
echo "=== 实际启动 nusc_vis_pred.py（timeout 180s，仅验证启动阶段）==="
timeout 180 python tools/maptrv2/nusc_vis_pred.py \
  "$REPO/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py" \
  /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --show-dir /home/wayne/maptr2_work/outputs/vis_pred \
  --score-thresh 0.3 2>&1 | tail -25
echo "=== exit pipeline done ==="
