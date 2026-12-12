import json, pickle, os
MINI = "/home/wayne/bev_mapper/datasets/nuScenes/v1.0-mini"
PKL = "/home/wayne/maptr2_work/data/infos/nuscenes_map_infos_temporal_train.pkl"
d = pickle.load(open(PKL, "rb"))
i = d["infos"][0]
print("=== info sample paths ===")
print("lidar_path:", i["lidar_path"])
for cam, meta in i["cams"].items():
    print(cam, "data_path:", meta.get("data_path"))
print("=== mini samples dir sample ===")
sd = f"{MINI}/../samples"
for root, dirs, files in os.walk(sd):
    if files:
        print("dir:", root)
        for f in files[:3]:
            print("   ", f)
        break
