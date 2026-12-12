#!/bin/bash
# 模拟用户当前所在目录：tools/maptrv2
cd /home/wayne/maptr2_work/third_party/MapTR/tools/maptrv2
echo "=== 起始目录: $(pwd) ==="

echo ""
echo "=== 照抄手册 7.1 前三行 preparation ==="
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
echo "准备后目录: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"
echo "conda env: $CONDA_DEFAULT_ENV"

echo ""
echo "=== 验证四个路径全部存在 ==="
for p in \
  tools/maptrv2/nusc_vis_pred.py \
  /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \
  /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  /home/wayne/maptr2_work/outputs/vis_pred; do
  [ -e "$p" ] && echo "  [OK]   $p" || echo "  [MISS] $p"
done

echo ""
echo "=== plugin import（无 $PWD 污染）==="
python -c "from projects.mmdet3d_plugin.datasets.builder import build_dataloader; print('  projects import OK')" 2>&1 | tail -1
