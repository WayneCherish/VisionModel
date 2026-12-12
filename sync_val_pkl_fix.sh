#!/bin/bash
SRC=/mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30
DST=/home/wayne/maptr2_work
echo "=== sync manual ==="
cp -f "$SRC/MapTRv2_操作手册.md" "$DST/docs/MapTRv2_操作手册.md"
echo "  win=$(stat -c %s "$SRC/MapTRv2_操作手册.md") wsl=$(stat -c %s "$DST/docs/MapTRv2_操作手册.md")"
echo "=== sync mini vis scripts ==="
mkdir -p "$DST/scripts"
cp -f "$SRC/make_mini_vis_cfg.py" "$DST/scripts/make_mini_vis_cfg.py"
cp -f "$SRC/runpy_vis_with_inverse_patch.py" "$DST/scripts/runpy_vis_with_inverse_patch.py"
cp -f "$SRC/run_vis_mini_patched.sh" "$DST/scripts/run_vis_mini_patched.sh"
ls -l "$DST/scripts/make_mini_vis_cfg.py" "$DST/scripts/runpy_vis_with_inverse_patch.py" "$DST/scripts/run_vis_mini_patched.sh"
echo "=== sample images in WSL outputs ==="
ls -lah "$DST/outputs/vis_pred_mini/n015-2018-11-21-19-38-26+0800_1542800995397176/PRED_MAP_plot.png" 2>/dev/null
