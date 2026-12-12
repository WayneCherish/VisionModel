#!/usr/bin/env bash
set -e
BASE=/home/wayne/maptr2_work/data/nuscenes
SRC=/home/wayne/bev_mapper/datasets/nuScenes

# 移除上一步误建的嵌套链接
rm -f "$BASE/nuScenes"

# pkl 里的路径是 ./data/nuscenes/samples/... 和 ./data/nuscenes/v1.0-mini/...
# 把 mini 数据的各子目录链接到 data/nuscenes/ 下（不移动、不复制原数据）
for d in samples sweeps maps can_bus v1.0-mini; do
  if [ -e "$SRC/$d" ] && [ ! -e "$BASE/$d" ]; then
    ln -s "$SRC/$d" "$BASE/$d"
    echo "[link] $BASE/$d -> $SRC/$d"
  fi
done

echo "=== verify ==="
ls -ld "$BASE"/*
echo "=== cam path test ==="
# 单个 here-doc，显式指定解释器（python3 可能是 numpy 2.x 的 base，加载 pkl 会报 numpy._core）
PY_BIN=/home/wayne/miniconda3/envs/MapTRv2/bin/python
"$PY_BIN" <<'PY'
import pickle, os
p="/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl"
d=pickle.load(open(p,"rb"))
ok=miss=0
miss_examples=[]
for i in d["infos"][:10]:
    for cam,m in i["cams"].items():
        rel=m["data_path"].replace("./data/nuscenes/","").lstrip("./")
        f=os.path.join("/home/wayne/maptr2_work/data/nuscenes",rel)
        if os.path.exists(f): ok+=1
        else:
            miss+=1
            if len(miss_examples)<3: miss_examples.append(f)
print("cam files exist:",ok," missing:",miss)
for e in miss_examples: print("  MISS:",e)
PY
