#!/bin/bash
REPO=/home/wayne/maptr2_work/third_party/MapTR
echo "=== nusc_vis_pred.py 152-250 行（主循环选帧逻辑）==="
sed -n '152,250p' "$REPO/tools/maptrv2/nusc_vis_pred.py"

echo ""
echo "=== CANDIDATE 是否出现在 mini pkl ==="
/home/wayne/miniconda3/envs/MapTRv2/bin/python -c "
import pickle
d=pickle.load(open('/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl','rb'))
toks=set(i['token'] for i in d['infos'])
print('mini tokens:', len(toks))
print('sample token:', list(toks)[0])
"
