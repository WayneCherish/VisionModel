#!/bin/bash
BASE=/home/wayne/maptr2_work/outputs/vis_pred_mini
DST=/mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30
SAMPLE="n015-2018-11-21-19-38-26+0800_1542800995397176"
echo "=== dir exists check ==="
ls -ld "$BASE/$SAMPLE"
cp "$BASE/$SAMPLE/PRED_MAP_plot.png" "$DST/pred_map_mini_sample.png" && echo "pred copied"
cp "$BASE/$SAMPLE/GT_fixednum_pts_MAP.png" "$DST/gt_map_mini_sample.png" && echo "gt copied"
cp "$BASE/$SAMPLE/surroud_view.jpg" "$DST/surround_mini_sample.jpg" && echo "surround copied"
ls -lah "$DST"/*mini_sample* 2>/dev/null
