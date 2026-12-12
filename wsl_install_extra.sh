#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/install_extra.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

echo "=== install mmdet3d extra deps ==="
pip install "networkx==2.8.8" nuscenes-devkit plyfile "scikit-image<0.22" tensorboard 2>&1 | tail -15
echo "=== verify ==="
python - <<'PY'
mods = ['numba', 'networkx', 'nuscenes', 'plyfile', 'skimage', 'tensorboard']
for m in mods:
    try:
        mod = __import__(m)
        print('[OK]', m, getattr(mod, '__version__', '?'))
    except Exception as e:
        print('[FAIL]', m, e)
PY
echo "=== DONE ==="
