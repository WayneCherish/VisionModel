#!/bin/bash
REPO=/home/wayne/maptr2_work/third_party/MapTR
echo "=== 1. mini pkl 首个 info 的 key（是否含 annotation/gt）==="
/home/wayne/miniconda3/envs/MapTRv2/bin/python -c "
import pickle
d=pickle.load(open('/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl','rb'))
i=d['infos'][0]
print('info keys:', sorted(i.keys()))
for k in ['annotation','gt_masks','map_ann','vector_map']:
    print(k, 'present' if k in i else 'ABSENT', (type(i[k]).__name__ if k in i else ''))
"

echo ""
echo "=== 2. vectormap_pipeline 读 info 的哪些字段 ==="
sed -n '1102,1170p' "$REPO/projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py"

echo ""
echo "=== 3. 7.0 推理脚本是怎么绕过地图的（is_vis_on_test 设置）==="
grep -nE "is_vis_on_test|ann_file|map_ann_file|prepare_test_data" /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/wsl_run_mini_inference2.sh 2>/dev/null | head -20
