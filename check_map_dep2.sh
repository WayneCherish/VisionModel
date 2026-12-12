#!/usr/bin/env bash
cd /home/wayne/maptr2_work/third_party/MapTR
F=projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py
echo "=== __getitem__ 1387-1420 ==="
sed -n '1387,1420p' "$F"
echo "=== __init__ 1029-1075 ==="
sed -n '1029,1075p' "$F"
echo "=== VectorizedLocalMap init location ==="
grep -rn "class VectorizedLocalMap" projects/mmdet3d_plugin/ | head -3
echo "=== does __init__ load map anns? ==="
grep -nE "ann_file|load_anns|mmcv.load|pickle.load" "$F" | sed -n '1,25p'
