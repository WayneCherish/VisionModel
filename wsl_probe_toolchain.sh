#!/usr/bin/env bash
echo "=== network ==="
curl -I -s --max-time 8 https://github.com 2>&1 | head -3
echo "=== git ==="
git --version 2>&1
echo "=== compilers ==="
gcc --version 2>&1 | head -1
g++ --version 2>&1 | head -1
echo "=== nvcc ==="
nvcc --version 2>&1 | tail -4 || true
echo "=== ninja / cmake ==="
ninja --version 2>&1 || true
cmake --version 2>&1 | head -1 || true
echo "=== ffmpeg ==="
ffmpeg -version 2>&1 | head -1 || true
echo "=== conda version ==="
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda --version 2>&1
echo "=== free disk /home ==="
df -h /home 2>&1 | tail -2
