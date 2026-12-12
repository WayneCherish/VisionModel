#!/usr/bin/env python3
"""Build a custom info pkl for MapTRv2 mini experiments.

The stock mini pkl (242 frames) is built by filtering the *train* split pkl
against mini sample tokens.  nuScenes mini has 404 samples across 10 scenes;
the other 162 live in the *val* split pkl.  This script lets you pick frames
from either/both splits and write a new pkl that downstream scripts can use
directly via --info-pkl.

Why filter at all?  Each info already contains the vectorized map GT
`annotation` (divider/ped_crossing/boundary/centerline), precomputed from map
expansion v1.3.  Only frames present in the full train/val pkl carry this GT,
so we can run visualization without downloading map expansion geojson.

Usage (from WSL, MapTRv2 conda env; absolute paths only):
  # 1) all 404 mini frames (train 242 + val 162)
  python /home/wayne/maptr2_work/scripts/build_custom_infos.py --preset all404

  # 2) only 2 scenes
  python /home/wayne/maptr2_work/scripts/build_custom_infos.py \
      --scenes scene-0061,scene-0655

  # 3) first 40 frames of scene-0061, every 3rd frame
  python /home/wayne/maptr2_work/scripts/build_custom_infos.py \
      --scenes scene-0061 --max-per-scene 40 --step 3

  # 4) N frames evenly sampled across all mini scenes
  python /home/wayne/maptr2_work/scripts/build_custom_infos.py --nframes 60

Output: /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_custom_<tag>.pkl
"""
import argparse
import json
import os
import pickle
from collections import Counter

MINI_ROOT = "/home/wayne/bev_mapper/datasets/nuScenes/v1.0-mini"
PKL_TRAIN = "/home/wayne/maptr2_work/data/infos/nuscenes_map_infos_temporal_train.pkl"
PKL_VAL = "/home/wayne/maptr2_work/data/infos/nuscenes_map_infos_temporal_val.pkl"
OUT_DIR = "/home/wayne/maptr2_work/data/nuscenes"


def load_mini_meta():
    samples = json.load(open(os.path.join(MINI_ROOT, "sample.json")))
    scenes = json.load(open(os.path.join(MINI_ROOT, "scene.json")))
    sname = {s["token"]: s["name"] for s in scenes}
    tokens = {s["token"] for s in samples}
    return tokens, sname


def load_infos(splits):
    mini_tokens, sname = load_mini_meta()
    all_infos = []
    for sp in splits:
        path = PKL_TRAIN if sp == "train" else PKL_VAL
        d = pickle.load(open(path, "rb"))
        hits = [i for i in d["infos"] if i["token"] in mini_tokens]
        for i in hits:
            i["_split"] = sp
            i["_scene_name"] = sname.get(i["scene_token"], "?")
        all_infos.extend(hits)
    # dedup by token (should be none between train/val)
    seen, uniq = set(), []
    for i in all_infos:
        if i["token"] not in seen:
            seen.add(i["token"])
            uniq.append(i)
    return uniq, sname


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["all404", "train242", "val162"],
                   help="quick presets (overrides split selection)")
    p.add_argument("--splits", default="train,val", help="comma list: train,val")
    p.add_argument("--scenes", default="", help="comma list of scene names, e.g. scene-0061,scene-0655")
    p.add_argument("--max-per-scene", type=int, default=0, help="keep first N frames per scene (0=all)")
    p.add_argument("--step", type=int, default=1, help="keep every N-th frame within a scene")
    p.add_argument("--nframes", type=int, default=0, help="evenly sample this many frames overall")
    p.add_argument("--out", default="", help="explicit output pkl path")
    p.add_argument("--tag", default="custom", help="output name tag if --out not given")
    args = p.parse_args()

    if args.preset == "all404":
        args.splits = "train,val"
    elif args.preset == "train242":
        args.splits = "train"
    elif args.preset == "val162":
        args.splits = "val"

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    infos, sname = load_infos(splits)
    print("source splits:", splits, "-> mini frames:", len(infos))

    # scene filter
    if args.scenes:
        wanted = set(s.strip() for s in args.scenes.split(",") if s.strip())
        infos = [i for i in infos if i["_scene_name"] in wanted]
        print("after scene filter:", len(infos), "scenes:",
              dict(Counter(i["_scene_name"] for i in infos)))

    # per-scene cap + step (preserve source order)
    if args.max_per_scene or args.step > 1:
        by_scene = {}
        for i in infos:
            by_scene.setdefault(i["scene_token"], []).append(i)
        picked = []
        for st, lst in by_scene.items():
            sel = lst[::args.step]
            if args.max_per_scene:
                sel = sel[:args.max_per_scene]
            picked.extend(sel)
        infos = sorted(picked, key=lambda i: i["timestamp"])
        print("after cap/step:", len(infos))

    # even overall sampling
    if args.nframes and args.nframes < len(infos):
        idxs = sorted(set(int(round(k * (len(infos) - 1) / (args.nframes - 1)))
                          for k in range(args.nframes)))
        infos = [infos[k] for k in idxs]
        print("after even sampling:", len(infos))

    # strip helper keys before pickling (keep pkl schema compatible)
    for i in infos:
        i.pop("_split", None)
        i.pop("_scene_name", None)

    out = args.out or os.path.join(OUT_DIR, "nuscenes_map_infos_%s.pkl" % args.tag)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    pickle.dump({"infos": infos, "metadata": {"version": "v1.0-mini", "custom": True}},
                open(out, "wb"))
    print("WROTE:", out, os.path.getsize(out) // 1024, "KB")
    print("scene breakdown:", dict(Counter(sname.get(i["scene_token"], "?") for i in infos)))


if __name__ == "__main__":
    main()
