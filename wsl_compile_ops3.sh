#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/compile_ops3.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

ENV=/home/wayne/miniconda3/envs/MapTRv2
export CUDA_HOME=/usr
export TORCH_CUDA_ARCH_LIST="8.6"
export CC="$ENV/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$ENV/bin/x86_64-conda-linux-gnu-g++"
export MMCV_WITH_OPS=1
# NVCC host compiler: prepend conda gcc 9 to PATH with a symlink named gcc
mkdir -p "$ENV/bin/nvcc_ccbin"
ln -sf "$CC" "$ENV/bin/nvcc_ccbin/gcc"
ln -sf "$CXX" "$ENV/bin/nvcc_ccbin/g++"
export PATH="$ENV/bin/nvcc_ccbin:$ENV/bin:$PATH"

echo "=== compilers ==="
gcc --version 2>&1 | head -1
g++ --version 2>&1 | head -1
nvcc --version 2>&1 | tail -2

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
