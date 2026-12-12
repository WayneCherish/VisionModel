#!/bin/bash
REPO=/home/wayne/maptr2_work/third_party/MapTR
echo "=== 1. nusc_vis_pred.py argparse ==="
grep -n "add_argument\|parse_args\|parser\." "$REPO/tools/maptrv2/nusc_vis_pred.py" | head -40

echo ""
echo "=== 2. nusc_vis_pred.py 前 45 行 (main/入口) ==="
sed -n '1,45p' "$REPO/tools/maptrv2/nusc_vis_pred.py"

echo ""
echo "=== 3. 配置文件是否存在 ==="
ls -l "$REPO/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py" 2>&1
echo "--- 所有 maptrv2 nusc 配置 ---"
find "$REPO/projects/configs" -type f -name "*nusc*" | sort | head -20

echo ""
echo "=== 4. generate_video.py 真实位置 ==="
find "$REPO/tools" -type f -iname "*video*" | sort
echo "--- tools 目录树 ---"
find "$REPO/tools" -maxdepth 2 -type d | sort

echo ""
echo "=== 5. 权重与 outputs 目录 ==="
ls -l /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth 2>&1
ls -ld /home/wayne/maptr2_work/outputs/ 2>&1
echo "--- 从 tools/maptrv2 回退两级是什么 ---"
cd "$REPO/tools/maptrv2" && pwd && echo "../../ = $(cd ../.. && pwd)" && echo "../../../ = $(cd ../../.. && pwd)"
