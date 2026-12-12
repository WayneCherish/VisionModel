#!/usr/bin/env bash
echo "=== Google Drive checkpoint reachability ==="
curl -s -o /dev/null -w "gdrive HTTP %{http_code}\n" --max-time 12 -L "https://drive.google.com/uc?export=download&id=1AmQ3fT-J-MM4B8kh_9Gm2G5guM92Agww"
echo "=== HuggingFace MapTR search ==="
curl -s --max-time 12 "https://huggingface.co/api/models?search=MapTR&limit=10" 2>&1 | head -c 2000
echo ""
echo "=== nuScenes map expansion presence ==="
find /home/wayne/bev_mapper/datasets/nuScenes/maps -type f | head -10
echo "=== nuscenes devkit in any env ==="
find /home/wayne/miniconda3/envs -maxdepth 4 -type d -name "nuscenes*" 2>/dev/null | head -10
