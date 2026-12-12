#!/bin/bash
# 7.1 在 mini 上出图：wrapper 注入 inverse CPU patch + mini config
REPO=/home/wayne/maptr2_work/third_party/MapTR
cd "$REPO"
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
export PYTHONPATH="$REPO"
MINI_CFG="$REPO/projects/configs/maptrv2/maptrv2_nusc_r50_24ep_mini_vis.py"

rm -rf /home/wayne/maptr2_work/outputs/vis_pred_mini
echo "=== 跑 7.1 mini + inverse patch（timeout 300s）==="
timeout 300 python /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/runpy_vis_with_inverse_patch.py \
  tools/maptrv2/nusc_vis_pred.py \
  "$MINI_CFG" \
  /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --show-dir /home/wayne/maptr2_work/outputs/vis_pred_mini \
  --score-thresh 0.3 2>&1 | grep -E "PATCH|INFO|error|Error|Traceback|DONE|BEGIN|vis_pred|RuntimeError|Warning" | tail -30
echo "=== 输出文件统计 ==="
find /home/wayne/maptr2_work/outputs/vis_pred_mini -type f 2>/dev/null | wc -l
find /home/wayne/maptr2_work/outputs/vis_pred_mini -type f 2>/dev/null | head -12
echo "=== done ==="
