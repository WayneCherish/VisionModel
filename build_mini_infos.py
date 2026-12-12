"""从全量 trainval pkl 中过滤出 mini 数据实际存在的帧，生成 mini 专用 info pkl。
关键：mini 的 404 帧中 242 帧在 trainval pkl 内有对应 info（含已矢量化的地图 GT annotation）。
不需要 map expansion geojson —— annotation 已预存在 pkl 中。
"""
import json, pickle, os

MINI = "/home/wayne/bev_mapper/datasets/nuScenes/v1.0-mini"
PKL = "/home/wayne/maptr2_work/data/infos/nuscenes_map_infos_temporal_train.pkl"
OUT = "/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

# mini 实际存在的 sample token（sample.json 是 keyframe，对应 info token）
mini_samples = json.load(open(f"{MINI}/sample.json"))
mini_tokens = set(s["token"] for s in mini_samples)

d = pickle.load(open(PKL, "rb"))
infos = [i for i in d["infos"] if i.get("token") in mini_tokens]
print("full infos:", len(d["infos"]), "-> mini-matching:", len(infos))

# 验证这些 info 引用的图像文件是否真实存在于 mini 目录
# 注意：pkl 里的 data_path 形如 "./data/nuscenes/samples/CAM_FRONT/xxx.jpg"，
# 前缀 "./data/nuscenes/" 属于仓库内相对路径，拼到数据集根之前必须剥掉，
# 否则会得到 /…/nuScenes/./data/nuscenes/samples/... 这样的错误路径（误报 miss）。
# 正确基准：仓库根下的 data/nuscenes/（由 link_mini_data.sh 建的符号链接指向真实 mini 数据）
REPO_DATA = "/home/wayne/maptr2_work/data/nuscenes"
exist = 0
miss = 0
miss_examples = []
for i in infos[:10]:
    cams = i.get("cams", {})
    for cam, meta in cams.items():
        p = meta.get("data_path", "")
        rel = p.replace("./data/nuscenes/", "").lstrip("./")
        f = os.path.join(REPO_DATA, rel)
        if os.path.exists(f):
            exist += 1
        else:
            miss += 1
            if len(miss_examples) < 3:
                miss_examples.append(f)
print("sample cam paths exist:", exist, "miss:", miss)
for e in miss_examples:
    print("  MISS:", e)

out = {"infos": infos, "metadata": d.get("metadata", {})}
pickle.dump(out, open(OUT, "wb"))
print("wrote:", OUT, os.path.getsize(OUT) // 1024 // 1024, "MB")
