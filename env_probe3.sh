#!/usr/bin/env bash
echo "=== Ubuntu distro: autoware bevformer build/install ==="
find /home/wayne/autoware/build/autoware_tensorrt_bevformer /home/wayne/autoware/install/autoware_tensorrt_bevformer -maxdepth 3 2>/dev/null | head -80

echo "=== Ubuntu distro: source repo ==="
find /home/wayne/autoware/src -maxdepth 5 -iname "*bevformer*" 2>/dev/null | head -40

echo "=== Ubuntu distro: conda / python ==="
which conda python python3 2>/dev/null || true
ls -d /opt/conda /home/wayne/miniconda3 /home/wayne/anaconda3 2>/dev/null || true

echo "=== Ubuntu distro: nvidia / jetpack hints ==="
uname -a
nvidia-smi --query-gpu=name,driver_version --format=csv 2>&1 | head -5 || true
