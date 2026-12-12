#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/install.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh

echo "=== STEP 1: remove wrong py3.10 clone ==="
conda remove -n MapTRv2 --all -y 2>&1 | tail -5

echo "=== STEP 2: create py3.8 env ==="
conda create -n MapTRv2 python=3.8 -y 2>&1 | tail -8
conda activate MapTRv2
python --version

echo "=== STEP 3: pip mirror ==="
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/
pip config set global.trusted-host mirrors.aliyun.com

echo "=== STEP 4: torch 1.9.1+cu111 from aliyun ==="
pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 \
  -f https://mirrors.aliyun.com/pytorch-wheels/cu111/ 2>&1 | tail -12
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "=== STEP 5: mmcv-full 1.4.0 ==="
pip install mmcv-full==1.4.0 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html 2>&1 | tail -10
python -c "import mmcv; print('mmcv', mmcv.__version__)"

echo "=== STEP 6: mmdet / mmseg / timm / shapely ==="
pip install mmdet==2.14.0 mmsegmentation==0.14.1 timm shapely==1.8.5.post1 2>&1 | tail -12
python -c "import mmdet, mmseg, timm, shapely; print('mmdet',mmdet.__version__,'mmseg',mmseg.__version__)"

echo "=== STEP 7: mmdetection3d ==="
cd /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d
python setup.py develop 2>&1 | tail -12

echo "=== STEP 8: GKT op ==="
cd /home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install 2>&1 | tail -15

echo "=== FINAL: env check ==="
python -c "import torch,mmcv,mmdet,mmseg,mmdet3d; print('ALL OK', torch.__version__, mmcv.__version__, mmdet.__version__)"
echo "=== DONE ==="
