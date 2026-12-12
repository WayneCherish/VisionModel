#!/usr/bin/env bash
SRC=/mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30
cp "$SRC/maptr2_postprocess.py" "$SRC/maptr2_unit_test.py" /home/wayne/maptr2_work/tests/
cd /home/wayne/maptr2_work/tests
echo "=== run tests with base python (numpy available) ==="
/home/wayne/miniconda3/bin/python maptr2_unit_test.py 2>&1
echo "=== detailed assertions ==="
/home/wayne/miniconda3/bin/python - <<'PY'
import sys
sys.path.insert(0, '.')
from maptr2_postprocess import MapPostProcessor
import numpy as np
pp = MapPostProcessor()
s = pp._simplify(np.array([[0,0],[1,0],[2,0],[3,0]], dtype=np.float32), 0.1)
print('simplify collinear ->', len(s), 'points:', s.tolist())
w = pp._ego_to_world(np.array([[1,0]], dtype=np.float32), np.array([10.,20.,0.]))
print('ego->world ->', w.tolist())
r = pp(np.zeros((2,3,2), dtype=np.float32), np.array([0.9,0.1]), np.array([0,1]), np.array([0.,0.,0.]))
print('threshold kept ->', len(r))
PY
echo "=== exit ==="
