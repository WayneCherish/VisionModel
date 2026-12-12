#!/usr/bin/env python3
"""
Dump MapTRv2 model output tensors for one frame into structured JSON.

This is the "输出解析" step of the deployment manual (chapter 1.2).
It runs ONE frame of real inference and writes every intermediate stage:
  raw pts_3d (m0,m1) -> threshold -> axis transform (m1,-m0) -> ego->world
so downstream (C++ post-process / control) can be validated numerically.

Run (WSL-A, MapTRv2 conda env, from repo root):
    conda activate MapTRv2
    cd /home/wayne/maptr2_work/third_party/MapTR
    export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
    python /home/wayne/maptr2_work/deploy/dump_model_output.py \
      --config /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \
      --checkpoint /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
      --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl \
      --out /home/wayne/maptr2_work/outputs/dump_frame0.json \
      --frame 0 --score-thresh 0.3
"""
import argparse
import importlib
import json
import math
import os

import numpy as np
import torch

# cuSOLVER compatibility patch (same as AR demo)
_ORIG_INV = torch.inverse


def _cpu_inverse(x):
    if x.is_cuda and x.shape[-1] <= 8:
        return _ORIG_INV(x.cpu()).to(x.device)
    return _ORIG_INV(x)


torch.inverse = _cpu_inverse

CLASS_NAMES = ["divider", "ped_crossing", "boundary", "centerline"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--info-pkl", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--score-thresh", type=float, default=0.3)
    p.add_argument("--max-det", type=int, default=20, help="max detections to dump")
    return p.parse_args()


def build_model_and_loader(args):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader

    cfg = Config.fromfile(args.config)
    if getattr(cfg, "plugin", False):
        md = os.path.dirname(cfg.get("plugin_dir") or args.config)
        parts = md.strip("/").split("/")
        mp = parts[0]
        for m in parts[1:]:
            mp = mp + "." + m
        importlib.import_module(mp)

    tp = cfg.data.test
    tp["ann_file"] = args.info_pkl
    tp.pop("map_ann_file", None)
    tp["test_mode"] = True
    tp.pop("samples_per_gpu", None)
    ds = build_dataset(tp)
    ds.is_vis_on_test = False
    loader = build_dataloader(
        ds, samples_per_gpu=1, workers_per_gpu=0, dist=False,
        shuffle=False, nonshuffler_sampler=cfg.data.nonshuffler_sampler)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model = MMDataParallel(model.cuda(), device_ids=[0])
    model.eval()
    return model, loader


def to_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def main():
    args = parse_args()
    print("[dump] config    :", args.config)
    print("[dump] checkpoint:", args.checkpoint)

    model, loader = build_model_and_loader(args)
    result = None
    meta = None
    with torch.no_grad():
        for fi, data in enumerate(loader):
            if fi > args.frame:
                break
            if fi == args.frame:
                out = model(return_loss=False, rescale=True, **data)
                result = out[0]["pts_bbox"]
                meta = data["img_metas"][0].data[0][0]
    if result is None:
        raise SystemExit("[dump] frame %d not available" % args.frame)

    pts3d = to_numpy(result["pts_3d"])        # (N,20,2)
    scores = to_numpy(result["scores_3d"])    # (N,)
    labels = to_numpy(result["labels_3d"])    # (N,)

    # ego pose from pkl (world frame)
    import pickle
    with open(args.info_pkl, "rb") as f:
        infos = pickle.load(f)["infos"]
    info = infos[min(args.frame, len(infos) - 1)]
    tx, ty, _ = info["ego2global_translation"]
    qw, qx, qy, qz = info["ego2global_rotation"]
    # quaternion -> yaw (only yaw used for 2D transform)
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    c, s = math.cos(yaw), math.sin(yaw)

    keep = np.where(scores >= args.score_thresh)[0]
    print("[dump] raw dets: %d, kept(>=%.2f): %d" %
          (len(scores), args.score_thresh, len(keep)))

    dets = []
    for idx in keep[:args.max_det]:
        p = pts3d[idx]                       # (20,2) in (m0,m1)
        ex = p[:, 1]                         # forward  <- m1
        ey = -p[:, 0]                        # left     <- -m0
        wx = c * ex - s * ey + tx
        wy = s * ex + c * ey + ty
        lbl = int(labels[idx])
        dets.append({
            "label": lbl,
            "label_name": CLASS_NAMES[lbl] if lbl < len(CLASS_NAMES) else str(lbl),
            "score": float(scores[idx]),
            "pts_bev_shape": list(p.shape),
            "pts_bev_first2": np.round(p[:2], 3).tolist(),
            "pts_world_first2": np.round(np.stack([wx[:2], wy[:2]], 1), 3).tolist(),
        })

    out = {
        "frame": args.frame,
        "num_raw": int(len(scores)),
        "num_kept": int(len(keep)),
        "score_thresh": args.score_thresh,
        "pts_3d_shape": list(pts3d.shape),
        "scores_3d_shape": list(scores.shape),
        "labels_3d_shape": list(labels.shape),
        "ego_pose": {"x": tx, "y": ty, "yaw": yaw},
        "axis_convention": "pts_3d=(m0 lateral +-15m [+ = right], m1 longitudinal +-30m [+ = fwd]); ego=(m1,-m0)",
        "detections": dets,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[dump] wrote %s (%d detections dumped)" % (args.out, len(dets)))


if __name__ == "__main__":
    main()
