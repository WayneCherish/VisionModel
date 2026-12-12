#!/bin/bash
REPO=/home/wayne/maptr2_work/third_party/MapTR
cd "$REPO"
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

echo "=== 1. 降级 yapf 到 0.30.0（mmcv 1.4.0 需要 verify 参数）==="
pip install "yapf==0.30.0" 2>&1 | tail -4
python -c "import yapf; print('  yapf =', yapf.__version__)"
python -c "from yapf.yapflib.yapf_api import FormatCode; import inspect; print('  signature =', inspect.signature(FormatCode))"

echo ""
echo "=== 2. 重跑 7.1 smoke test（timeout 180s）==="
export PYTHONPATH="$PWD:$PYTHONPATH"
timeout 180 python tools/maptrv2/nusc_vis_pred.py \
  "$REPO/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py" \
  /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --show-dir /home/wayne/maptr2_work/outputs/vis_pred \
  --score-thresh 0.3 2>&1 | tail -22
echo "=== done ==="
