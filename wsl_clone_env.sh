#!/usr/bin/env bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
echo "=== clone MapTR -> MapTRv2 ==="
conda create -n MapTRv2 --clone MapTR -y 2>&1 | tail -20
echo "=== clone done ==="
conda env list
