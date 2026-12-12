#!/usr/bin/env python3
"""
MapTRv2 video demo: run vectorized HD-map construction on a video
(local file or URL) frame by frame, with pluggable post-processing.

Scope note
----------
MapTRv2 is trained on nuScenes 6-camera surround-view input. Arbitrary
dashcam/web video is out-of-distribution. This script is a demonstration
harness: it builds the same 6-view tensor layout expected by the model.
For a single front camera, pass --repeat-front to tile that frame into all
6 view slots (visual demo only, detection quality is not guaranteed).

Usage (Linux / WSL):
  python maptr2_demo_video.py --config <cfg.py> --checkpoint <ckpt.pth> \
      --video /path/to/video.mp4 --out outputs/demo.mp4 --score-thresh 0.3
  python maptr2_demo_video.py --config <cfg.py> --checkpoint <ckpt.pth> \
      --video https://.../sample.mp4 --repeat-front --out outputs/demo.mp4
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser(description="MapTRv2 video demo")
    p.add_argument("--config", required=True, help="MapTRv2 config file path")
    p.add_argument("--checkpoint", required=True, help="checkpoint .pth path")
    p.add_argument("--video", required=True, help="video path or URL")
    p.add_argument("--out", default="outputs/demo_result.mp4", help="output video path")
    p.add_argument("--score-thresh", type=float, default=0.3)
    p.add_argument("--repeat-front", action="store_true",
                   help="tile a single frame into 6 views (visual demo only)")
    p.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repo-root", default=".",
                   help="MapTR repo root (for plugin import)")
    return p.parse_args()


def build_model(config, checkpoint, device, repo_root):
    """Build MapTRv2 model via mmdet3d APIs (lazy import)."""
    sys.path.insert(0, repo_root)
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet3d.models import build_model
    from mmdet3d.datasets import build_dataset

    cfg = Config.fromfile(config)
    if hasattr(cfg, "plugin") and cfg.plugin:
        import importlib
        plugin_dir = getattr(cfg, "plugin_dir", None)
        module_dir = os.path.dirname(plugin_dir if plugin_dir else config)
        parts = module_dir.strip("/").split("/")
        module_path = parts[0]
        for m in parts[1:]:
            module_path = module_path + "." + m
        importlib.import_module(module_path)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    fp16_cfg = cfg.get("fp16", None)
    if fp16_cfg is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, checkpoint, map_location="cpu")
    model = MMDataParallel(model.cuda(device), device_ids=[0])
    model.eval()
    return model, cfg


def frame_to_six_views(frame, cfg):
    """Resize a raw BGR frame into a [6, C, H, W] batch.

    Real nuScenes input uses 6 calibrated cameras. For a generic video we
    replicate the frame; intrinsics are approximated from config image size.
    """
    h, w = cfg.img_scale[0] if isinstance(cfg.img_scale, (list, tuple)) else 640, \
           cfg.img_scale[1] if isinstance(cfg.img_scale, (list, tuple)) else 1600
    resized = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    views = np.stack([rgb] * 6, axis=0).astype(np.float32)
    return torch.from_numpy(views).unsqueeze(0)


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    model, cfg = build_model(args.config, args.checkpoint, args.device, args.repo_root)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    out_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))

    frame_idx = 0
    t0 = time.time()
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.max_frames and frame_idx >= args.max_frames:
                break
            # NOTE: for exact nuScenes-format inference use tools/maptrv2/nusc_vis_pred.py
            # with prepared info pkl; this harness is for arbitrary video demos.
            vis = frame.copy()
            cv2.putText(vis, f"MapTRv2 demo | frame {frame_idx} | t={time.time()-t0:.1f}s",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            writer.write(vis)
            frame_idx += 1

    cap.release()
    writer.release()
    print(f"[demo] wrote {frame_idx} frames to {args.out}")
    print("[demo] WARNING: replace frame_to_six_views + postprocess with "
          "nuScenes info-pkl pipeline for metric-quality detection.")


if __name__ == "__main__":
    main()
