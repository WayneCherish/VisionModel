#!/usr/bin/env bash
echo "=== verify annotation pkl ==="
/home/wayne/miniconda3/bin/python - <<'PY'
import pickle, os
for f in ['nuscenes_map_infos_temporal_train.pkl', 'nuscenes_map_infos_temporal_val.pkl']:
    p = '/home/wayne/maptr2_work/data/infos/' + f
    if not os.path.exists(p):
        print(f, 'MISSING'); continue
    with open(p, 'rb') as fh:
        data = pickle.load(fh)
    print(f, 'size=%.1fMB' % (os.path.getsize(p)/1e6), 'samples=', len(data))
    if data:
        k = list(data[0].keys())[:8]
        print('  keys:', k)
PY
