#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build a MapTRv2 info pkl from CUSTOM (non-nuScenes) video frames.

Why this script exists
----------------------
MapTRv2 does NOT read a video file for inference.  The dataset reads, for every
frame, an info dict from the ann_file pkl.  The model input is a list of image
files (info['cams'][cam]['data_path']) plus camera calibration.  So a custom
video must first be split into per-camera frame images, then indexed by a pkl.

Modes
-----
  --mode 6cam   : 6 cameras, keys in nuScenes training order
                  CAM_FRONT, CAM_FRONT_RIGHT, CAM_FRONT_LEFT,
                  CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT
  --mode front  : CAM_FRONT only (run AR demo with --front-only)

Frame layout (absolute paths are written into the pkl):
  <frames-root>/<CAM_NAME>/000000.jpg
  <frames-root>/<CAM_NAME>/000001.jpg
  ...

Two ways to populate frames-root:
  1) --videos "CAM_FRONT=/abs/a.mp4,CAM_FRONT_RIGHT=/abs/b.mp4,..."
     -> ffmpeg splits each video into %06d.jpg automatically
  2) pre-split frames already sitting in frames-root (no --videos)

Calibration
-----------
  --calib /abs/calib.json   See CALIBRATION SCHEMA in the doc.
  --export-calib            Write a calib.json template using the REAL nuScenes
                            mini calibration (frame 0) and copy N frames out of
                            the mini dataset into frames-root.  This is both a
                            template and a self-test fixture: a pkl built from
                            it must reproduce the E1 detection numbers.

CALIBRATION SCHEMA (JSON)
-------------------------
{
  "cam_order": ["CAM_FRONT", ...],
  "cams": {
    "CAM_FRONT": {
      "cam_intrinsic":            [[fx,0,cx],[0,fy,cy],[0,0,1]],
      "sensor2ego_translation":   [x,y,z],
      "sensor2ego_rotation":      [w,x,y,z],
      "sensor2lidar_translation": [x,y,z],
      "sensor2lidar_rotation":    [[..],[..],[..]],
      "ego2global_translation":   [x,y,z],
      "ego2global_rotation":      [w,x,y,z]
    }, ...
  },
  "lidar2ego_translation": [x,y,z],
  "lidar2ego_rotation":    [w,x,y,z],
  "ego2global_translation":[x,y,z],
  "ego2global_rotation":   [w,x,y,z],
  "can_bus": [18 floats],            # optional, zeros by default
  "map_location": "custom",
  "fps": 10.0
}

Coordinate convention (MUST match nuScenes, otherwise AR projection is wrong):
  ego  = (x forward, y left, z up)
  cam  = (x right,   y down, z forward)  -- nuScenes optical frame
  quaternion = [w, x, y, z]
  sensor2ego = lidar2ego @ sensor2lidar   (keep the two sets self-consistent)
  cam_intrinsic must be the K of the ORIGINAL (unscaled) image resolution;
  the pipeline applies its own fixed 0.5 scale to lidar2img.

Run with the MapTRv2 conda env (numpy 1.24 / pickle protocol compatible):
  conda activate MapTRv2
  python /home/wayne/maptr2_work/scripts/build_custom_video_infos.py ...
"""
import argparse
import json
import os
import pickle
import shutil
import subprocess

import numpy as np

ROOT = "/home/wayne/maptr2_work"
REPO = ROOT + "/third_party/MapTR"
MINI_PKL = ROOT + "/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl"
CAM_ORDER = [
    "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]
EMPTY_ANN = {"divider": [], "ped_crossing": [], "boundary": [], "centerline": []}


def parse_args():
    p = argparse.ArgumentParser(description="Build MapTRv2 info pkl from custom video frames")
    p.add_argument("--mode", choices=["6cam", "front"], default="6cam")
    p.add_argument("--frames-root", default=ROOT + "/inputs/custom_run1/frames")
    p.add_argument("--calib", default=ROOT + "/inputs/custom_run1/calib.json")
    p.add_argument("--out", default=ROOT + "/data/nuscenes/custom_run1_infos.pkl")
    p.add_argument("--videos", default="",
                   help="CAM=/abs/video.mp4,CAM2=/abs/video2.mp4 ; ffmpeg splits them")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--export-calib", action="store_true",
                   help="export calib.json + copy N mini frames (template / self-test)")
    p.add_argument("--mini-pkl", default=MINI_PKL)
    p.add_argument("--nframes", type=int, default=5)
    return p.parse_args()


def frame_path(frames_root, cam, idx):
    return os.path.join(frames_root, cam, "%06d.jpg" % idx)


def resolve_mini_path(p):
    """Resolve a pkl data_path like './data/nuscenes/samples/CAM_FRONT/xxx.jpg'."""
    if os.path.isabs(p):
        return p
    rel = p[2:] if p.startswith("./") else p
    cand = os.path.join(REPO, rel)
    if os.path.exists(cand):
        return cand
    cam = os.path.basename(os.path.dirname(p))
    return os.path.join(ROOT, "data/nuscenes/samples", cam, os.path.basename(p))


def count_frames(frames_root, cam):
    d = os.path.join(frames_root, cam)
    if not os.path.isdir(d):
        return 0
    return len([f for f in os.listdir(d) if f.lower().endswith((".jpg", ".png", ".jpeg"))])


def split_videos(spec, frames_root):
    if not spec.strip():
        return
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError("bad --videos item (need CAM=/abs/v.mp4): " + item)
        cam, src = item.split("=", 1)
        cam, src = cam.strip(), src.strip()
        if not os.path.isabs(src):
            raise ValueError("--videos path must be absolute: " + src)
        if not os.path.isfile(src):
            raise FileNotFoundError(src)
        dst_dir = os.path.join(frames_root, cam)
        os.makedirs(dst_dir, exist_ok=True)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src,
               os.path.join(dst_dir, "%06d.jpg")]
        print("[custom] splitting", cam, "->", dst_dir)
        subprocess.check_call(cmd)


# --------------------------------------------------------------------------
# export-calib: borrow REAL nuScenes calibration + copy frames as a fixture
# --------------------------------------------------------------------------
def export_calib(args):
    d = pickle.load(open(args.mini_pkl, "rb"))
    infos = d["infos"] if isinstance(d, dict) else d
    infos = infos[:args.nframes]
    i0 = infos[0]
    order = CAM_ORDER if args.mode == "6cam" else ["CAM_FRONT"]

    cams = {}
    for cam in order:
        ci = i0["cams"][cam]
        cams[cam] = {
            "cam_intrinsic": np.asarray(ci["cam_intrinsic"], dtype=np.float64).tolist(),
            "sensor2ego_translation": list(ci["sensor2ego_translation"]),
            "sensor2ego_rotation": list(ci["sensor2ego_rotation"]),
            "sensor2lidar_translation": np.asarray(ci["sensor2lidar_translation"], dtype=np.float64).tolist(),
            "sensor2lidar_rotation": np.asarray(ci["sensor2lidar_rotation"], dtype=np.float64).tolist(),
            "ego2global_translation": list(ci.get("ego2global_translation", i0["ego2global_translation"])),
            "ego2global_rotation": list(ci.get("ego2global_rotation", i0["ego2global_rotation"])),
        }
    calib = {
        "cam_order": order,
        "cams": cams,
        "lidar2ego_translation": list(i0["lidar2ego_translation"]),
        "lidar2ego_rotation": list(i0["lidar2ego_rotation"]),
        "ego2global_translation": list(i0["ego2global_translation"]),
        "ego2global_rotation": list(i0["ego2global_rotation"]),
        "can_bus": np.zeros(18, dtype=np.float64).tolist(),
        "map_location": "custom",
        "fps": args.fps,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.calib)), exist_ok=True)
    with open(args.calib, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2)
    print("[custom] WROTE calib template:", args.calib)

    n_copy = 0
    for idx, info in enumerate(infos):
        for cam in order:
            src = resolve_mini_path(info["cams"][cam]["data_path"])
            dst = frame_path(args.frames_root, cam, idx)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(src):
                raise FileNotFoundError("mini frame not found: " + src)
            shutil.copyfile(src, dst)
            n_copy += 1
    print("[custom] copied %d frames (%d frames x %d cams) -> %s"
          % (n_copy, len(infos), len(order), args.frames_root))
    print("[custom] now run WITHOUT --export-calib to build the pkl")


# --------------------------------------------------------------------------
# build: frames + calib -> info pkl
# --------------------------------------------------------------------------
def build(args):
    with open(args.calib, "r", encoding="utf-8") as f:
        calib = json.load(f)
    order = calib.get("cam_order") or (CAM_ORDER if args.mode == "6cam" else ["CAM_FRONT"])
    if args.mode == "front":
        order = ["CAM_FRONT"]
    for cam in order:
        if cam not in calib["cams"]:
            raise KeyError("calib.json missing camera: " + cam)

    split_videos(args.videos, args.frames_root)

    n = count_frames(args.frames_root, "CAM_FRONT")
    if n == 0:
        raise RuntimeError("no CAM_FRONT frames in " + os.path.join(args.frames_root, "CAM_FRONT"))
    for cam in order:
        m = count_frames(args.frames_root, cam)
        if m != n:
            raise RuntimeError("frame count mismatch: %s has %d, CAM_FRONT has %d" % (cam, m, n))
        for idx in range(n):
            fp = frame_path(args.frames_root, cam, idx)
            if not os.path.isfile(fp):
                raise FileNotFoundError("missing frame (must be %06d.jpg): " % idx + fp)

    fps = float(calib.get("fps", args.fps))
    e2g_t = list(calib["ego2global_translation"])
    e2g_r = list(calib["ego2global_rotation"])
    can_bus = np.asarray(calib.get("can_bus", [0.0] * 18), dtype=np.float64)
    if can_bus.shape != (18,):
        raise ValueError("can_bus must be length 18, got %s" % (can_bus.shape,))

    infos = []
    for idx in range(n):
        ts = int(idx * 1e6 / fps)
        cams = {}
        for cam in order:
            cc = calib["cams"][cam]
            cams[cam] = {
                "data_path": os.path.abspath(frame_path(args.frames_root, cam, idx)),
                "type": cam,
                "sample_data_token": "custom_%s_%06d" % (cam, idx),
                "timestamp": ts,
                "cam_intrinsic": np.asarray(cc["cam_intrinsic"], dtype=np.float64).copy(),
                "sensor2ego_translation": list(cc["sensor2ego_translation"]),
                "sensor2ego_rotation": list(cc["sensor2ego_rotation"]),
                "sensor2lidar_translation": np.asarray(cc["sensor2lidar_translation"], dtype=np.float64).copy(),
                "sensor2lidar_rotation": np.asarray(cc["sensor2lidar_rotation"], dtype=np.float64).copy(),
                "ego2global_translation": list(cc.get("ego2global_translation", e2g_t)),
                "ego2global_rotation": list(cc.get("ego2global_rotation", e2g_r)),
            }
        infos.append({
            "token": "custom_%06d" % idx,
            "scene_token": "custom_scene",
            "prev": "custom_%06d" % (idx - 1) if idx > 0 else "",
            "next": "custom_%06d" % (idx + 1) if idx < n - 1 else "",
            "frame_idx": idx,
            "timestamp": ts,
            "lidar_path": "",
            "sweeps": [],
            # dataset mutates can_bus in place -> each frame needs its OWN copy
            "can_bus": can_bus.copy(),
            "ego2global_translation": list(e2g_t),
            "ego2global_rotation": list(e2g_r),
            "lidar2ego_translation": list(calib["lidar2ego_translation"]),
            "lidar2ego_rotation": list(calib["lidar2ego_rotation"]),
            "map_location": calib.get("map_location", "custom"),
            "annotation": dict(EMPTY_ANN),
            "cams": cams,
        })

    out = args.out
    if args.mode == "front" and not out.endswith("_front.pkl"):
        out = out.replace(".pkl", "_front.pkl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"infos": infos, "metadata": {"version": "custom"}}, f)
    print("[custom] WROTE %s : %d frames, %d cams, first data_path=%s"
          % (out, n, len(order), infos[0]["cams"]["CAM_FRONT"]["data_path"]))
    print("[custom] next: run maptr2_ar_demo.py with --info-pkl %s" % out)
    if args.mode == "front":
        print("[custom] front mode: remember --front-only (or name the pkl *_front.pkl)")


def main():
    args = parse_args()
    if args.export_calib:
        export_calib(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
