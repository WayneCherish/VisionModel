"""Generate a CAM_FRONT-only info pkl from the existing mini pkl.
Dataset loads cameras via `for cam_type, cam_info in info['cams'].items()`,
so keeping only CAM_FRONT makes the model see a single view.
"""
import pickle, os

SRC = "/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl"
DST = "/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini_front.pkl"

d = pickle.load(open(SRC, "rb"))
infos = d["infos"]
out = []
for i in infos:
    j = dict(i)
    j["cams"] = {"CAM_FRONT": i["cams"]["CAM_FRONT"]} if "CAM_FRONT" in i.get("cams", {}) else {}
    out.append(j)
pickle.dump({"infos": out, "metadata": d.get("metadata", {})}, open(DST, "wb"))
print("frames:", len(out), "->", DST, os.path.getsize(DST) // 1024, "KB")
print("cam per frame:", [list(i["cams"].keys()) for i in out[:2]])
