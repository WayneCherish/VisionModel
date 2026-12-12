#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/install_final.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

echo "=== FIX: downgrade timm to 0.9.5 (torch 1.9 compatible) ==="
pip install timm==0.9.5 2>&1 | tail -5
python -c "import timm; print('timm', timm.__version__)" 2>&1

echo "=== STEP D: mmdetection3d ==="
cd /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d
python setup.py develop 2>&1 | tail -15
python -c "import mmdet3d; print('mmdet3d', mmdet3d.__version__)" 2>&1

echo "=== STEP E: GKT op ==="
cd /home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install 2>&1 | tail -20
python -c "from mmdet3d.ops import GeometricKernelAttention; print('GKT op OK')" 2>&1 || true

echo "=== FINAL CHECK ==="
python -c "import torch,mmcv,mmdet,mmseg,mmdet3d,timm; print('ALL OK | torch',torch.__version__,'| mmcv',mmcv.__version__,'| mmdet',mmdet.__version__,'| mmdet3d',mmdet3d.__version__,'| timm',timm.__version__,'| cuda',torch.cuda.is_available())" 2>&1
echo "=== DONE ==="
