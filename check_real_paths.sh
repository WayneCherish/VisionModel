#!/usr/bin/env bash
echo "=== 1. home root (~) scripts ==="
ls -l /home/wayne/*.py /home/wayne/*.sh 2>/dev/null || echo "  [none] no .py/.sh directly in ~"
echo "=== 2. ~/maptr2_work/scripts/ ==="
ls -1 /home/wayne/maptr2_work/scripts/ 2>/dev/null
echo "=== 3. ~/maptr2_work/demo/ ==="
ls -1 /home/wayne/maptr2_work/demo/ 2>/dev/null || echo "  [none]"
echo "=== 4. ~/maptr2_work/tests/ ==="
ls -1 /home/wayne/maptr2_work/tests/ 2>/dev/null || echo "  [none]"
echo "=== 5. ~/maptr2_work/ top level ==="
ls -1 /home/wayne/maptr2_work/ 2>/dev/null
echo "=== 6. ckpts ==="
ls -lh /home/wayne/maptr2_work/ckpts/ 2>/dev/null
echo "=== 7. repo + vis script ==="
ls -l /home/wayne/maptr2_work/third_party/MapTR/tools/maptrv2/nusc_vis_pred.py 2>/dev/null || echo "  [MISS] vis script"
echo "=== 8. data/nuscenes ==="
ls -1 /home/wayne/maptr2_work/data/nuscenes/ 2>/dev/null
echo "=== 9. docs ==="
ls -1 /home/wayne/maptr2_work/docs/ 2>/dev/null
echo "=== DONE ==="
