#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/install_gcc9.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

echo "=== install gcc/g++ 9.4 from conda-forge ==="
conda install -c conda-forge gcc_linux-64=9.4 gxx_linux-64=9.4 -y 2>&1 | tail -15
echo "=== verify conda gcc ==="
which x86_64-linux-gnu-gcc x86_64-linux-gnu-g++ 2>/dev/null
x86_64-linux-gnu-gcc --version 2>&1 | head -1

echo "=== set compiler env and recompile ==="
export CUDA_HOME=/usr
export TORCH_CUDA_ARCH_LIST="8.6"
export CC=x86_64-linux-gnu-gcc
export CXX=x86_64-linux-gnu-g++
export MMCV_WITH_OPS=1

echo "--- mmdetection3d ---"
cd /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d
python setup.py develop 2>&1 | tail -20
python -c "import mmdet3d; print('mmdet3d OK', mmdet3d.__version__)" 2>&1

echo "--- GKT op ---"
cd /home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install 2>&1 | tail -15

echo "=== final check ==="
python -c "import torch,mmcv,mmdet,mmseg,mmdet3d,timm; print('ALL OK | torch',torch.__version__,'| mmcv',mmcv.__version__,'| mmdet',mmdet.__version__,'| mmdet3d',mmdet3d.__version__,'| cuda',torch.cuda.is_available())" 2>&1
echo "=== DONE ==="
