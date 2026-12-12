#!/usr/bin/env bash
P=/home/wayne/miniconda3/envs/MapTR/bin/python

echo "=== MapTR env: mm / nuscenes related packages ==="
"$P" -m pip list 2>/dev/null | grep -i -E "mm|nuscene|det|seg|quaternion|pint|shapely|lyft|opencv|numpy|torch" || true

echo "=== UFLDV2 python version ==="
/home/wayne/miniconda3/envs/UFLDV2/bin/python --version 2>&1 || true

echo "=== other conda installations / bevformer envs ==="
find /home/wayne /opt -maxdepth 5 -type d \( -iname "bevformer*" -o -iname "bev_former*" \) 2>/dev/null | head -30
ls -d /opt/conda /usr/local/miniconda* /home/wayne/*conda*/envs/* 2>/dev/null | head -40

echo "=== nuScenes mini scene count ==="
$P - <<'PY'
import json
base = "/home/wayne/bev_mapper/datasets/nuScenes/v1.0-mini/"
for fn in ("scene.json", "sample.json", "sample_annotation.json", "map.json"):
    try:
        data = json.load(open(base + fn))
        print(fn, len(data))
    except Exception as exc:
        print(fn, "ERR", exc)
PY

echo "=== nuScenes maps ==="
ls -lah /home/wayne/bev_mapper/datasets/nuScenes/maps | head -30

echo "=== MapTR env site-packages top-level (sample) ==="
ls /home/wayne/miniconda3/envs/MapTR/lib/python3.10/site-packages 2>/dev/null | head -80
