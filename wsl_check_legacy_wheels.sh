#!/usr/bin/env bash
echo "=== mmcv-full cu111/torch1.9 index ==="
curl -s --max-time 12 https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html 2>&1 | grep -o 'mmcv_full[^"#]*whl' | head -10
echo "=== torch 1.9.1 cu111 wheel HTTP ==="
curl -s -o /dev/null -w "%{http_code}\n" --max-time 12 -I https://download.pytorch.org/whl/cu111/torch-1.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl
echo "=== github clone speed test (MapTR repo size) ==="
curl -s -I --max-time 10 https://github.com/hustvl/MapTR.git | head -3
