#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/compile_ops6.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

export CUDA_HOME=/usr
export TORCH_CUDA_ARCH_LIST="8.6"
export CC=/usr/bin/gcc-10
export CXX=/usr/bin/g++-10
unset CPLUS_INCLUDE_PATH C_INCLUDE_PATH
export MMCV_WITH_OPS=1
mkdir -p /tmp/nvcc_ccbin
ln -sf /usr/bin/gcc-10 /tmp/nvcc_ccbin/gcc
ln -sf /usr/bin/g++-10 /tmp/nvcc_ccbin/g++
export PATH="/tmp/nvcc_ccbin:$PATH"

echo "=== compilers ==="
gcc --version 2>&1 | head -1
nvcc --version 2>&1 | tail -2

echo "=== cleanup previous failed builds ==="
rm -rf /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/build
rm -rf /home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn/build

echo "=== compile mmdetection3d ==="
cd /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d
python setup.py develop 2>&1 | tail -20
python -c "import mmdet3d; print('mmdet3d OK', mmdet3d.__version__)" 2>&1

echo "=== compile GKT op ==="
cd /home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install 2>&1 | tail -15

echo "=== final check ==="
python -c "import torch,mmcv,mmdet,mmseg,mmdet3d,timm; print('ALL OK | torch',torch.__version__,'| mmcv',mmcv.__version__,'| mmdet',mmdet.__version__,'| mmdet3d',mmdet3d.__version__,'| cuda',torch.cuda.is_available())" 2>&1
echo "=== DONE ==="
