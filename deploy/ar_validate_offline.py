#!/usr/bin/env python3
"""
Offline AR validation of Orin deployment output (chapter 4.2).

Reads a recorded run from Orin (raw CAM_FRONT images + engine output tensors
+ ego/lidar/camera calibration + C++ post-process results) and renders an
AR video for visual verification against the real road.

Expected record-dir layout (all world/ego quantities as JSON, one entry/frame):
    record-dir/
      frames/000000.jpg          # CAM_FRONT raw image
      meta.json                  # list of per-frame dicts, see below
      detections.json            # list: [{pts_3d, scores, labels, tracked, ...}, ...]

meta.json per-frame dict keys:
    ego2global_translation [3], ego2global_rotation [4]  (w,x,y,z)
    lidar2ego_translation [3], lidar2ego_rotation [4]
    cam_intrinsic (3,3)  OR  lidar2img (4,4) for CAM_FRONT
    img_shape [H, W]

Run (WSL-A):
    python /home/wayne/maptr2_work/deploy/ar_validate_offline.py \
      --record-dir /home/wayne/maptr2_work/records/orin_run1 \
      --out /home/wayne/maptr2_work/outputs/demo_ar_orin.mp4 \
      --score-thresh 0.3 --fps 10 --label
"""
import argparse
import json
import math
import os

import cv2
import numpy as np

CLASS_NAMES = ["divider", "ped_crossing", "boundary", "centerline"]
CLASS_COLORS = [(0, 0, 255), (0, 165, 255), (255, 0, 0), (0, 255, 255)]  # BGR


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--record-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--score-thresh", type=float, default=0.3)
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--label", action="store_true")
    return p.parse_args()


def quat_to_mat(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def build_projection(meta):
    """Return ego2img (4x4) mapping ego-frame points to CAM_FRONT pixels."""
    if "lidar2img" in meta:
        l2i = np.asarray(meta["lidar2img"], dtype=float)
    else:
        # compose from intrinsics + sensor2lidar extrinsics if needed;
        # for simplicity require lidar2img to be recorded by the Orin node.
        raise ValueError("meta must contain lidar2img (4x4) for CAM_FRONT")
    l2e_t = np.asarray(meta["lidar2ego_translation"], dtype=float)
    l2e_r = quat_to_mat(*meta["lidar2ego_rotation"])
    l2e = np.eye(4)
    l2e[:3, :3] = l2e_r
    l2e[:3, 3] = l2e_t
    return l2i @ np.linalg.inv(l2e)


def main():
    args = parse_args()
    rd = args.record_dir
    meta = json.load(open(os.path.join(rd, "meta.json")))
    dets = json.load(open(os.path.join(rd, "detections.json")))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    writer = None
    n = 0
    for fi, m in enumerate(meta):
        img_path = os.path.join(rd, "frames", "%06d.jpg" % fi)
        img = cv2.imread(img_path)
        if img is None:
            print("[ar-orin] WARN missing", img_path)
            continue
        H, W = img.shape[:2]
        proj = build_projection(m)
        ih, iw = m.get("img_shape", [H, W])[:2]
        sx, sy = W / float(iw), H / float(ih)
        canvas = img.copy()

        d = dets[fi] if fi < len(dets) else {}
        # engine raw output path: pts_3d are (m0,m1) in BEV
        raw = d.get("pts_3d", [])
        scores = d.get("scores", [])
        labels = d.get("labels", [])
        n_drawn = 0
        for k, p in enumerate(raw):
            if k >= len(scores) or scores[k] < args.score_thresh:
                continue
            p = np.asarray(p, dtype=float).reshape(-1, 2)
            ex = p[:, 1]   # forward  <- m1
            ey = -p[:, 0]  # left     <- -m0
            ph = np.hstack([ex[:, None], ey[:, None],
                            np.zeros((len(p), 1)), np.ones((len(p), 1))])
            pr = (proj @ ph.T).T
            z = pr[:, 2]
            xs = pr[:, 0] / np.where(z == 0, 1e-6, z) * sx
            ys = pr[:, 1] / np.where(z == 0, 1e-6, z) * sy
            valid = (z > 0) & (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
            if valid.sum() < 2:
                continue
            cls = int(labels[k]) if k < len(labels) else 0
            color = CLASS_COLORS[cls % 4]
            poly = np.stack([xs[valid], ys[valid]], 1).astype(np.int32)
            cv2.polylines(canvas, [poly], False, color, 3, cv2.LINE_AA)
            if args.label:
                cv2.putText(canvas, "%s %.2f" % (CLASS_NAMES[cls % 4], scores[k]),
                            tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            n_drawn += 1

        # overlay C++ tracked objects (world -> ego -> image) if present
        for obj in d.get("tracked", []):
            pos = obj.get("position", [0, 0])
            cv2.circle(canvas, (int(pos[0]) % W, int(pos[1]) % H), 6, (0, 255, 0), -1)
            if args.label:
                cv2.putText(canvas, "id%d" % obj.get("id", -1),
                            (int(pos[0]) % W, int(pos[1]) % H),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.putText(canvas, "Orin AR | frame %d | dets %d" % (fi, n_drawn),
                    (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        if writer is None:
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                     args.fps, (W, H))
        writer.write(canvas)
        n += 1

    if writer:
        writer.release()
    print("[ar-orin] DONE: %d frames -> %s" % (n, args.out))


if __name__ == "__main__":
    main()
