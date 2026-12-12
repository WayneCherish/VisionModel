#!/bin/bash
REPO=/home/wayne/maptr2_work/third_party/MapTR
echo "=== 1. config 里 ann_file / data_root / map_ann_file / vis 开关 ==="
grep -nE "ann_file|data_root|map_ann_file|is_vis_on_test|version" "$REPO/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py" | head -30

echo ""
echo "=== 2. nusc_vis_pred.py 里 is_vis_on_test / ann_file / map 用法 ==="
grep -nE "is_vis_on_test|ann_file|map_ann_file|data_root|show_dir" "$REPO/tools/maptrv2/nusc_vis_pred.py" | head -40

echo ""
echo "=== 3. 现有 pkl 清单 ==="
ls -lah /home/wayne/maptr2_work/data/nuscenes/*.pkl 2>/dev/null

echo ""
echo "=== 4. 7.0 mini pkl 的 key 与帧数（确认能否喂给 7.1）==="
/home/wayne/miniconda3/envs/MapTRv2/bin/python -c "
import pickle
for p in ['/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl','/home/wayne/maptr2_work/data/infos/nuscenes_map_infos_temporal_val.pkl']:
    try:
        d=pickle.load(open(p,'rb'))
        print(p.split('/')[-1], '->', list(d.keys()), 'infos=', len(d.get('infos',[])))
    except Exception as e:
        print(p.split('/')[-1], 'ERR', str(e)[:80])
"

echo ""
echo "=== 5. dataset 里 is_vis_on_test 分支 ==="
grep -nE "is_vis_on_test|prepare_test_data|vectormap_pipeline|map_ann_file" "$REPO/projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py" | head -30
