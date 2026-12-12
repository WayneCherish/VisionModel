#!/usr/bin/env bash
cd /home/wayne/maptr2_work/third_party/MapTR
F=projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py
echo "=== file exists? ==="
ls -l "$F"
echo "=== class + map deps ==="
grep -nE "class CustomNuScenesOfflineLocalMapDataset|map_ann_file|map_anns|NuScenesMap|geojson|def __init__|def __getitem__|test_mode|vector_map" "$F" | head -60
