#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/compile_ops.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

export CUDA_HOME=/usr
export PATH=/usr/bin:$PATH
export TORCH_CUDA_ARCH_LIST="8.9"
export MMCV_WITH_OPS=1

echo "=== nvcc check ==="
nvcc --version 2>&1 | tail -3

echo "=== install ninja for faster build ==="
pip install ninja -q 2>&1 | tail -3

echo "=== compile mmdetection3d ==="
cd /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d
python setup.py develop 2>&1 | tail -30
python -c "import mmdet3d; print('mmdet3d OK', mmdet3d.__version__)" 2>&1

echo "=== compile GKT op ==="
cd /home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install 2>&1 | tail -25

echo "=== final import check ==="
python -c "import torch,mmcv,mmdet,mmseg,mmdet3d,timm; print('ALL OK | torch',torch.__version__,'| mmcv',mmcv.__version__,'| mmdet',mmdet.__version__,'| mmdet3d',mmdet3d.__version__,'| cuda',torch.cuda.is_available())" 2>&1
echo "=== DONE ==="
