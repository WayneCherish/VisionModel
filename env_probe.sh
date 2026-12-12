#!/usr/bin/env bash
PROBE=/mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/env_probe.py
for p in \
  /home/wayne/miniconda3/bin/python \
  /home/wayne/miniconda3/envs/AW/bin/python \
  /home/wayne/miniconda3/envs/MapTR/bin/python \
  /home/wayne/miniconda3/envs/UFLDV2/bin/python \
  /home/wayne/miniconda3/envs/VINS/bin/python
do
  echo "===== $p ====="
  "$p" "$PROBE" 2>&1
done
