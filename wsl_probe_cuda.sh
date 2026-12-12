#!/usr/bin/env bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
echo "=== torch CUDA config ==="
python - <<'PY'
import torch
print('torch', torch.__version__)
print('cuda available', torch.cuda.is_available())
print('torch.version.cuda', torch.version.cuda)
print('torch_cuda_lib', torch.utils.cpp_extension.CUDA_HOME)
PY
echo "=== find nvcc in conda/pkgs ==="
find /home/wayne/miniconda3 -name nvcc -type f 2>/dev/null | head -10
echo "=== system cuda dirs ==="
ls -d /usr/local/cuda* 2>/dev/null || true
echo "=== conda cuda-nvcc 11.1 search ==="
conda search -c nvidia cuda-nvcc=11.1 2>&1 | tail -8
