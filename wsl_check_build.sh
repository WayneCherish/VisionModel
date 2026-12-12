#!/usr/bin/env bash
echo "=== repo layout ==="
ls -lah /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d | head -25
echo "=== GKT op source ==="
find /home/wayne/maptr2_work/third_party/MapTR -type d -name "geometric_kernel_attn" 2>/dev/null
echo "=== prebuilt .so files ==="
find /home/wayne/maptr2_work/third_party/MapTR -name "*.so" 2>/dev/null | head -10
echo "=== cuda toolkit via apt cache ==="
apt-cache policy nvidia-cuda-toolkit 2>/dev/null | head -8
echo "=== conda nvcc availability ==="
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda search -c nvidia cuda-nvcc 2>/dev/null | grep -E "^cuda-nvcc" | tail -8
echo "=== pytorch wheel speed test (first 2MB) ==="
curl -s -o /dev/null -w "http=%{http_code} speed=%{speed_download}B/s size=%{size_download}\n" --max-time 20 -r 0-2000000 https://download.pytorch.org/whl/cu111/torch-1.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl
