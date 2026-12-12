#!/bin/bash
REPO=/home/wayne/maptr2_work/third_party/MapTR
F="$REPO/projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py"
echo "=== 1. dataset __init__ 里 vector_map / NuScenes / map 相关 ==="
sed -n '1030,1100p' "$F"

echo ""
echo "=== 2. VectorizedLocalMap 定义位置 ==="
grep -rn "class VectorizedLocalMap" "$REPO" --include="*.py" | head -5

echo ""
echo "=== 3. gen_vectorized_samples 是否读 geojson ==="
grep -rln "def gen_vectorized_samples" "$REPO" --include="*.py" | head -3
