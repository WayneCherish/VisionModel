#!/usr/bin/env bash
SRC=/mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30
DST=/home/wayne/maptr2_work/scripts
mkdir -p "$DST"
for f in build_mini_infos.py link_mini_data.sh wsl_run_mini_inference2.sh inspect_det_results.py verify_paths.py diag_inverse.py run_inspect.sh wsl_verify_ckpt.sh verify_ckpt.py wsl_load_ckpt_model.sh; do
  cp -v "$SRC/$f" "$DST/$f"
done
echo "=== synced ==="
ls -1 "$DST"/*.sh "$DST"/*.py 2>/dev/null | xargs -n1 basename
