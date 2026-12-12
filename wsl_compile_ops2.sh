#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/compile_ops2.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

export CUDA_HOME=/usr
export PATH=/usr/bin:$PATH
export TORCH_CUDA_ARCH_LIST="8.6"
export MMCV_WITH_OPS=1

echo "=== compile mmdetection3d with arch 8.6 ==="
cd /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d
python setup.py develop 2>&1 | tail -25
python -c "import mmdet3d; print('mmdet3d OK', mmdet3d.__version__)" 2>&1

echo "=== compile GKT op with arch 8.6 ==="
cd /home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install 2>&1 | tail -20

echo "=== final import check ==="
python -c "import torch,mmcv,mmdet,mmseg,mmdet3d,timm; print('ALL OK | torch',torch.__version__,'| mmcv',mmcv.__version__,'| mmdet',mmdet.__version__,'| mmdet3d',mmdet3d.__version__,'| timm',timm.__version__,'| cuda',torch.cuda.is_available())" 2>&1
echo "=== DONE ==="
