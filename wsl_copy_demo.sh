#!/usr/bin/env bash
SRC=/mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30
DST=/home/wayne/maptr2_work
cp "$SRC/maptr2_demo_video.py" "$DST/demo/maptr2_demo_video.py"
cp "$SRC/maptr2_postprocess.py" "$DST/demo/maptr2_postprocess.py"
cp "$SRC/maptr2_unit_test.py" "$DST/tests/maptr2_unit_test.py"
cp "$SRC/MapTRv2_操作手册.md" "$DST/docs/MapTRv2_操作手册.md"
cp "$SRC/wsl_install_env.sh" "$DST/scripts/install.sh"
echo "=== copied files ==="
ls -lah "$DST/demo" "$DST/tests" "$DST/docs" "$DST/scripts" | head -40
