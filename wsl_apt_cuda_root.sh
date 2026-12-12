#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/apt_cuda_root.log
exec > >(tee -a "$LOG") 2>&1
echo "=== apt install nvidia-cuda-toolkit as root ==="
apt-get update -qq 2>&1 | tail -5
DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-cuda-toolkit 2>&1 | tail -30
echo "=== verify ==="
nvcc --version 2>&1 | tail -4
ls -d /usr/local/cuda* 2>/dev/null
echo "=== DONE ==="
