#!/bin/bash
# 验证 7.1 修正后命令：从仓库根执行，绝对路径参数
REPO=/home/wayne/maptr2_work/third_party/MapTR
MANUAL_SRC=/mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/MapTRv2_操作手册.md
MANUAL_DST=/home/wayne/maptr2_work/docs/MapTRv2_操作手册.md

echo "=== 0. 同步手册到 WSL 副本 ==="
mkdir -p "$(dirname "$MANUAL_DST")"
cp "$MANUAL_SRC" "$MANUAL_DST" && echo "  synced: $MANUAL_DST ($(stat -c %s "$MANUAL_DST") bytes)"

echo ""
echo "=== 1. 模拟修正命令的路径解析（在仓库根） ==="
cd "$REPO"
echo "PWD=$(pwd)"
CFG="$REPO/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py"
CKPT="/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth"
SHOWDIR="/home/wayne/maptr2_work/outputs/vis_pred"
for p in "tools/maptrv2/nusc_vis_pred.py" "$CFG" "$CKPT" "tools/maptr/generate_video.py"; do
  [ -e "$p" ] && echo "  [OK]   $p" || echo "  [MISS] $p"
done
echo "  [DIR]  show-dir 父目录存在: $([ -d "$(dirname "$SHOWDIR")" ] && echo YES || echo NO)（脚本会自动 mkdir）"

echo ""
echo "=== 2. 参数接口核对（脚本 parse_args 定义） ==="
python3 - <<'PY' 2>/dev/null || /home/wayne/miniconda3/bin/python - <<'PY'
import re
p="/home/wayne/maptr2_work/third_party/MapTR/tools/maptrv2/nusc_vis_pred.py"
s=open(p).read()
args=re.findall(r"add_argument\(\s*['\"]([^'\"]+)['\"]", s)
print("  nusc_vis_pred.py 参数:", args)
p2="/home/wayne/maptr2_work/third_party/MapTR/tools/maptr/generate_video.py"
s2=open(p2).read()
args2=re.findall(r"add_argument\(\s*['\"]([^'\"]+)['\"]", s2)
print("  generate_video.py 参数:", args2)
PY

echo ""
echo "=== 3. 手册 7.1 关键行确认 ==="
grep -n "REPO=\|python tools/maptrv2/nusc_vis_pred.py\|--show-dir\|generate_video.py\|脚本所在目录" "$MANUAL_DST" | head -12
