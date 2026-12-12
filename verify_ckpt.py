import torch
p = "/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth"
print("loading:", p)
sd = torch.load(p, map_location="cpu")
print("top-level type:", type(sd).__name__)
if isinstance(sd, dict):
    print("top-level keys:", list(sd.keys())[:10])
    # 常见结构: {'state_dict': {...}} 或直接 state_dict
    target = sd.get("state_dict", sd)
    if isinstance(target, dict):
        print("weight tensor count:", len(target))
        for k in list(target.keys())[:5]:
            v = target[k]
            print(" ", k, getattr(v, "shape", type(v).__name__))
else:
    print("unexpected format")
print("CHECKPOINT OK")
