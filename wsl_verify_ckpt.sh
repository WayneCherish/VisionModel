#!/usr/bin/env bash
# 校验下载完成的 MapTRv2 权重文件
set -e
SRC="/mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/ckpts/maptrv2_nusc_r50_24ep.pth"
DST="/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth"
EXPECT=484938157

echo "=== 1. Windows 侧文件 ==="
ls -lah "$SRC"
ACTUAL=$(stat -c %s "$SRC")
echo "size=$ACTUAL  expected=$EXPECT"

if [ "$ACTUAL" -ne "$EXPECT" ]; then
  echo "[WARN] size mismatch! re-download may be needed."
else
  echo "[OK] size matches exactly."
fi

echo "=== 2. 复制到 WSL ==="
mkdir -p /home/wayne/maptr2_work/ckpts
cp -v "$SRC" "$DST"
ls -lah "$DST"

echo "=== 3. torch.load 校验 ==="
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
python /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/verify_ckpt.py 2>&1 | tail -20
echo "=== DONE ==="
