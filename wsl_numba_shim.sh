#!/usr/bin/env bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
SP=/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages

echo "=== create numba.errors compatibility shim ==="
# mmdet3d 0.17 imports 'from numba.errors import NumbaPerformanceWarning'
# numba 0.57 moved it to numba.core.errors; create a shim module.
cat > "$SP/numba_errors_shim.py" <<'PY'
from numba.core.errors import NumbaPerformanceWarning, NumbaWarning
PY
# register as submodule numba.errors via a .pth trick: create numba/errors.py
NUMBA_DIR=$(python -c "import numba,os;print(os.path.dirname(numba.__file__))")
echo "numba dir: $NUMBA_DIR"
cat > "$NUMBA_DIR/errors.py" <<'PY'
from numba.core.errors import *  # noqa: F401,F403
PY
python -c "from numba.errors import NumbaPerformanceWarning; print('numba.errors shim OK', NumbaPerformanceWarning)" 2>&1

echo "=== retry plugin import ==="
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=$PWD:$PYTHONPATH
python - <<'PY' 2>&1 | tail -20
import importlib
importlib.import_module('projects.mmdet3d_plugin')
print('[OK] plugin imported')
PY
