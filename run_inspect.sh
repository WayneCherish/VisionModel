#!/usr/bin/env bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=$PWD:$PYTHONPATH
python /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/inspect_det_results.py 2>&1 | grep -E "===|keys:|shape=|score range|predicted classes|INSPECT|Error|Traceback"
