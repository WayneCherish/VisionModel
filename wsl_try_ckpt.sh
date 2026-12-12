#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/ckpt_download.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
D=/home/wayne/maptr2_work/ckpts
mkdir -p "$D"
cd "$D"

echo "=== test gdrive endpoints ==="
curl -s -o /dev/null -w "drive.google.com: %{http_code}\n" --max-time 10 "https://drive.google.com/file/d/1AmQ3fT-J-MM4B8kh_9Gm2G5guM92Agww/view"
curl -s -o /dev/null -w "docs.google.com: %{http_code}\n" --max-time 10 "https://docs.google.com/uc?id=1AmQ3fT-J-MM4B8kh_9Gm2G5guM92Agww"

echo "=== try gdown ==="
pip install gdown -q 2>&1 | tail -2
timeout 180 gdown --id 1AmQ3fT-J-MM4B8kh_9Gm2G5guM92Agww -O maptrv2_nusc_r50_24ep.pth 2>&1 | tail -10
ls -lah maptrv2_nusc_r50_24ep.pth 2>/dev/null || echo "checkpoint not downloaded"

echo "=== try resnet50 backbone (pytorch official, reachable) ==="
curl -L -C - --retry 5 --max-time 300 -o resnet50-19c8e357.pth \
  https://download.pytorch.org/models/resnet50-19c8e357.pth 2>&1 | tail -3
ls -lah resnet50-19c8e357.pth 2>/dev/null
echo "=== DONE ==="
