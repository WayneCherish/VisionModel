#!/usr/bin/env bash
for tv in 2.7 2.6 2.5 2.4 2.3 2.2 2.1; do
  url="https://download.openmmlab.com/mmcv/dist/cu118/torch${tv}/index.html"
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 8 "$url")
  echo "torch${tv}: HTTP ${code}"
done
echo "=== mmcv pandas index sample (torch2.7) ==="
curl -s --max-time 10 https://download.openmmlab.com/mmcv/dist/cu118/torch2.7/index.html 2>&1 | head -20
