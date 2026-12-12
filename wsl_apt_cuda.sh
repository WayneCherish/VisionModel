#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/apt_cuda.log
exec > >(tee -a "$LOG") 2>&1
echo "=== apt install nvidia-cuda-toolkit (CUDA 11.5) ==="
sudo apt-get update -qq 2>&1 | tail -3
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y nvidia-cuda-toolkit 2>&1 | tail -20
echo "=== verify nvcc ==="
nvcc --version 2>&1 | tail -4
echo "=== cuda home ==="
ls -d /usr/local/cuda* 2>/dev/null
ls /usr/include/cuda_runtime_api.h 2>/dev/null || ls /usr/local/cuda/include/cuda_runtime_api.h 2>/dev/null
echo "=== DONE ==="
