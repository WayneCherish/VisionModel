#!/usr/bin/env bash
SRC=/mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30
DST=/home/wayne/maptr2_work/scripts
echo "=== sync fixed scripts ==="
cp -v "$SRC/build_mini_infos.py" "$DST/build_mini_infos.py"
cp -v "$SRC/link_mini_data.sh" "$DST/link_mini_data.sh"
cp -v "$SRC/wsl_run_mini_inference2.sh" "$DST/wsl_run_mini_inference2.sh"

source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

echo "=== verify fix 1: build_mini_infos cam path ==="
python "$DST/build_mini_infos.py" 2>&1 | grep -E "full infos|cam paths|MISS|wrote"

echo "=== verify fix 2: link_mini_data heredoc no warning ==="
bash "$DST/link_mini_data.sh" 2>&1 | grep -E "cam files|MISS|warning|here-document"

echo "=== verify fix 3: inference det count ==="
bash "$DST/wsl_run_mini_inference2.sh" 2>&1 | grep -E "frame [0-9]|dets=|DONE|det_groups"
echo "=== DONE ==="
