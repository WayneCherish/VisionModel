#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/install_nvcc.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

echo "=== install nvcc via pip (nvidia-cuda-nvcc-cu11) ==="
pip install nvidia-cuda-nvcc-cu11==11.8.89 2>&1 | tail -8
echo "=== locate nvcc ==="
python - <<'PY'
import nvidia.cuda_nvcc, os
p = os.path.dirname(nvidia.cuda_nvcc.__file__)
print('nvcc pkg path:', p)
PY
NVCC=$(python -c "import nvidia.cuda_nvcc,os;print(os.path.join(os.path.dirname(nvidia.cuda_nvcc.__file__),'bin','nvcc'))")
echo "NVCC=$NVCC"
ls -lah "$NVCC" 2>/dev/null || true
"$NVCC" --version 2>&1 | tail -4 || true

echo "=== set CUDA_HOME to nvcc pkg root and retry mmdet3d ==="
export CUDA_HOME=$(python -c "import nvidia.cuda_nvcc,os;print(os.path.dirname(nvidia.cuda_nvcc.__file__))")
export TORCH_CUDA_ARCH_LIST="8.9"
cd /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d
python setup.py develop 2>&1 | tail -25
echo "=== DONE ==="
