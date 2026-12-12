import json, pickle

mini_dir = "/home/wayne/bev_mapper/datasets/nuScenes/v1.0-mini"
pkl_path = "/home/wayne/maptr2_work/data/infos/nuscenes_map_infos_temporal_train.pkl"

# mini sample tokens
mini_samples = json.load(open(f"{mini_dir}/sample.json"))
mini_tokens = set(s["token"] for s in mini_samples)
print("mini samples:", len(mini_tokens))

# tokens in full train pkl
d = pickle.load(open(pkl_path, "rb"))
infos = d["infos"]
print("pkl infos:", len(infos))
info_tokens = set(i.get("token") for i in infos)

overlap = mini_tokens & info_tokens
print("overlap:", len(overlap), "/", len(mini_tokens))

# 看一条 info 的字段，确认数据结构
if infos:
    print("info keys sample:", list(infos[0].keys())[:20])
