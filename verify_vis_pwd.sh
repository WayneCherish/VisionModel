#!/bin/bash
REPO=/home/wayne/maptr2_work/third_party/MapTR

echo "########## A. 从仓库根运行（手册假设的基准） ##########"
cd "$REPO"
echo "PWD = $(pwd)"
echo "-- 相对路径解析 --"
for p in \
  "tools/maptrv2/nusc_vis_pred.py" \
  "projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py" \
  "../../ckpts/maptrv2_nusc_r50_24ep.pth" \
  "../../outputs/vis_pred" \
  "tools/maptr/generate_video.py"; do
  if [ -e "$p" ]; then echo "  [OK]   $p  ->  $(cd $(dirname "$p") 2>/dev/null && pwd)/$(basename "$p")"; else echo "  [MISS] $p"; fi
done
echo "-- import 测试 (仓库根) --"
source /home/wayne/miniconda3/etc/profile.d/conda.sh; conda activate MapTRv2
PYTHONPATH=. python -c "from projects.mmdet3d_plugin.datasets.builder import build_dataloader; print('  projects import OK')" 2>&1 | tail -2

echo ""
echo "########## B. 从 tools/maptrv2 运行（用户当前所在） ##########"
cd "$REPO/tools/maptrv2"
echo "PWD = $(pwd)"
echo "-- 手册原样命令的相对路径解析 --"
for p in \
  "tools/maptrv2/nusc_vis_pred.py" \
  "projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py" \
  "../../ckpts/maptrv2_nusc_r50_24ep.pth" \
  "../../outputs/vis_pred"; do
  if [ -e "$p" ]; then echo "  [OK]   $p"; else echo "  [MISS] $p  (展开=$(cd $(dirname "$p") 2>/dev/null && pwd)/$(basename "$p"))"; fi
done
echo "-- 从 tools/maptrv2 回退层级 --"
echo "  ../      = $(cd .. && pwd)"
echo "  ../../   = $(cd ../.. && pwd)"
echo "  ../../../= $(cd ../../.. && pwd)"
echo "-- import 测试 (tools/maptrv2, 不设 PYTHONPATH) --"
python -c "from projects.mmdet3d_plugin.datasets.builder import build_dataloader; print('  projects import OK')" 2>&1 | tail -3
