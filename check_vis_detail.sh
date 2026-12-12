#!/bin/bash
REPO=/home/wayne/maptr2_work/third_party/MapTR
echo "=== nusc_vis_pred.py 74-140 行 (parse_args + main 开头) ==="
sed -n '74,140p' "$REPO/tools/maptrv2/nusc_vis_pred.py"

echo ""
echo "=== 查找 show-dir / show_cam / out_dir 的所有用法 ==="
grep -n "show.dir\|show_dir\|show-cam\|show_cam\|out_dir\|args\." "$REPO/tools/maptrv2/nusc_vis_pred.py" | head -40

echo ""
echo "=== sys.path.append 与 projects import (确认必须在仓库根运行) ==="
grep -n "sys.path\|from projects\|import projects" "$REPO/tools/maptrv2/nusc_vis_pred.py"

echo ""
echo "=== generate_video.py 用法 ==="
sed -n '1,40p' "$REPO/tools/maptr/generate_video.py"
