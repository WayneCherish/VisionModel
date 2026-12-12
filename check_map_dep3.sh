#!/usr/bin/env bash
cd /home/wayne/maptr2_work/third_party/MapTR
F=projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py
echo "=== prepare_test_data definition ==="
grep -n "def prepare_test_data" "$F"
L=$(grep -n "def prepare_test_data" "$F" | head -1 | cut -d: -f1)
sed -n "${L},$((L+45))p" "$F"
echo "=== VectorizedLocalMap init body 530-575 ==="
sed -n '530,575p' "$F"
