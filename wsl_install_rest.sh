#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/install_rest.log
exec > >(tee -a "$LOG") 2>&1
set -e
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
W=/home/wayne/maptr2_work/scripts/wheels
cd "$W"

echo "=== STEP A: install torch wheel WITH dependency resolution ==="
pip install --timeout 120 --retries 10 \
  ./torch-1.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl \
  ./torchvision-0.10.1%2Bcu111-cp38-cp38-linux_x86_64.whl 2>&1 | tail -15
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

echo "=== STEP B: mmcv-full 1.4.0 ==="
pip install mmcv-full==1.4.0 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html 2>&1 | tail -10
python -c "import mmcv; print('mmcv', mmcv.__version__)"

echo "=== STEP C: mmdet / mmseg / timm / shapely ==="
pip install mmdet==2.14.0 mmsegmentation==0.14.1 timm shapely==1.8.5.post1 2>&1 | tail -12
python -c "import mmdet, mmseg, timm, shapely; print('mmdet',mmdet.__version__,'mmseg',mmseg.__version__)"

echo "=== STEP D: mmdetection3d ==="
cd /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d
python setup.py develop 2>&1 | tail -12

echo "=== STEP E: GKT op ==="
cd /home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install 2>&1 | tail -15

echo "=== FINAL CHECK ==="
python -c "import torch,mmcv,mmdet,mmseg,mmdet3d; print('ALL OK | torch',torch.__version__,'| mmcv',mmcv.__version__,'| mmdet',mmdet.__version__,'| cuda',torch.cuda.is_available())"
echo "=== DONE ==="
