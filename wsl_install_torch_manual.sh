#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/install_torch_manual.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

WHEELDIR=/home/wayne/maptr2_work/scripts/wheels
mkdir -p "$WHEELDIR"
cd "$WHEELDIR" || exit 1

TORCH_W=torch-1.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl
TV_W=torchvision-0.10.1%2Bcu111-cp38-cp38-linux_x86_64.whl

echo "=== download torch wheel via curl resume (official source, retry) ==="
curl -L -C - --retry 10 --retry-delay 3 --retry-all-errors --max-time 1200 \
  -o "$TORCH_W" \
  "https://download.pytorch.org/whl/cu111/$TORCH_W" 2>&1 | tail -5
ls -lah "$TORCH_W"

echo "=== download torchvision wheel ==="
curl -L -C - --retry 10 --retry-delay 3 --retry-all-errors --max-time 600 \
  -o "$TV_W" \
  "https://download.pytorch.org/whl/cu111/$TV_W" 2>&1 | tail -5
ls -lah "$TV_W"

echo "=== install wheels ==="
pip install --no-index ./"$TORCH_W" ./"$TV_W" 2>&1 | tail -10
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "=== DONE ==="
