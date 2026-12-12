#!/usr/bin/env python3
"""
MapTRv2 AR video demo -- project BEV map detections onto the front camera view.

For each nuScenes sample this runs the MapTRv2 model with the real checkpoint,
then back-projects the detected vector map elements (pts_3d, ego BEV frame)
onto the CAM_FRONT image.  The result is an augmented-reality video:
raw front view + colored polylines (divider / ped_crossing / boundary).

Coordinate frames (IMPORTANT -- two bugs were fixed here):
    (1) HEIGHT: pts_3d has z=0 (ground plane) in the EGO frame, while
        lidar2img expects LiDAR-frame points (origin ~1.86 m above ground).
        Feeding raw points lifts everything by 1.86 m -> lines float near
        the horizon.  Fix: ego2img = lidar2img @ inv(lidar2ego).
    (2) AXES / 90-deg rotation: MapTRv2 stores pts_3d as (m0, m1) where
        m0 = lateral in [-15,15] (pc_range idx 0/3) and m1 = longitudinal in
        [-30,30] (idx 1/4, + = forward).  nuScenes EGO is (x=fwd, y=left, z=up),
        and m0 positive points to the RIGHT (i.e. ego y negative).
        Therefore the correct ego point is:  ego_x = m1, ego_y = -m0, z = 0.
        Feeding (m0, m1) directly swaps the axes -> lines lie ACROSS the road
        (the "rotated 90 degrees" symptom).
    Verified against GT annotations projected with the same transform.

Input video:
    --input-video is explicit.  It must contain the CAM_FRONT frames in the
    SAME ORDER as the info pkl (242 frames for mini).  If it is missing or has
    a different frame count, the script regenerates it from the pkl image
    paths automatically (so video frames <-> inference frames stay aligned).
    Use --no-autogen to disable auto-regeneration.

    CUSTOM (non-nuScenes) video: the model input is ALWAYS the image files
    listed in the info pkl (cams[*].data_path).  --input-video is by default
    only a frame-count alignment check, NOT an inference input and NOT the
    drawing background (the background is the pkl CAM_FRONT image).  Add
    --video-as-background to draw detections onto --input-video frames.
    That flag implies --no-autogen, so a frame-count mismatch raises instead
    of silently overwriting your video.

Front-camera-only mode:
    --front-only runs the model with ONLY CAM_FRONT as input.  It auto-builds
    a single-camera info pkl from --info-pkl (keeping only CAM_FRONT in cams)
    and patches MapTRv2.extract_img_feat: the stock code does `img.squeeze_()`
    when batch==1, which collapses [1,1,3,H,W] to 3D and breaks ResNet.
    NOTE: the checkpoint was trained on 6 cameras, so single-view detection
    is weaker (fewer / lower-score dets) than the 6-camera pipeline.

Usage (run from the MapTR repo root, MapTRv2 conda env):
    conda activate MapTRv2
    cd /home/wayne/maptr2_work/third_party/MapTR
    export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
    python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py \
        --config /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \
        --checkpoint /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
        --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl \
        --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 \
        --out /home/wayne/maptr2_work/outputs/demo_ar.mp4 \
        --score-thresh 0.3 --fps 10 --label
"""
import argparse
import importlib
import os
import time

import cv2
import numpy as np
import torch

# --- compatibility patch: cuSOLVER in torch1.9 vs new driver -------------
_ORIG_INV = torch.inverse


def _cpu_inverse(x):
    if x.is_cuda and x.shape[-1] <= 8:
        return _ORIG_INV(x.cpu()).to(x.device)
    return _ORIG_INV(x)


torch.inverse = _cpu_inverse

CLASS_COLORS = [
    (255, 0, 0),    # 0 divider        -> blue
    (0, 165, 255),  # 1 ped_crossing   -> orange
    (0, 0, 255),    # 2 boundary       -> red
    (255, 255, 0),  # 3 centerline     -> cyan
]
CLASS_NAMES = ["divider", "ped_crossing", "boundary", "centerline"]
CAM_NAME = "CAM_FRONT"


def parse_args():
    root = "/home/wayne/maptr2_work"
    p = argparse.ArgumentParser(description="MapTRv2 AR demo (BEV->front view)")
    p.add_argument("--config", default=root + "/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py")
    p.add_argument("--checkpoint", default=root + "/ckpts/maptrv2_nusc_r50_24ep.pth")
    p.add_argument("--info-pkl", default=root + "/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl")
    p.add_argument("--input-video", default=root + "/inputs/cam_front_mini.mp4",
                   help="explicit input video: CAM_FRONT frames in pkl order; auto-generated if missing/mismatched")
    p.add_argument("--out", default=root + "/outputs/demo_ar.mp4")
    p.add_argument("--score-thresh", type=float, default=0.3)
    p.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--cam", type=int, default=0, help="camera index in img_metas: 0=CAM_FRONT")
    p.add_argument("--line-width", type=int, default=3)
    p.add_argument("--label", action="store_true", help="draw class name + score labels")
    p.add_argument("--no-autogen", action="store_true", help="do not auto-regenerate input video")
    p.add_argument("--front-only", action="store_true",
                   help="use ONLY CAM_FRONT input: auto-build single-cam pkl + patch model squeeze bug")
    p.add_argument("--video-as-background", action="store_true",
                   help="draw detections on --input-video frames instead of pkl CAM_FRONT images (implies --no-autogen)")
    return p.parse_args()


def load_pkl(info_pkl):
    import pickle
    d = pickle.load(open(info_pkl, "rb"))
    return d["infos"] if isinstance(d, dict) and "infos" in d else d


def video_frame_count(path):
    if not os.path.exists(path):
        return -1
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def resolve_cam_path(info):
    p = info["cams"][CAM_NAME]["data_path"]
    if os.path.isabs(p):
        return p
    # pkl uses ./data/nuscenes/samples/... ; repo root has a symlink 'data'
    repo_root = "/home/wayne/maptr2_work/third_party/MapTR"
    q = os.path.join(repo_root, p)
    if os.path.exists(q):
        return q
    # fallback: dataset root + basename
    return os.path.join("/home/wayne/maptr2_work/data/nuscenes/samples/CAM_FRONT",
                        os.path.basename(p))


def ensure_input_video(args, infos):
    """Create the aligned CAM_FRONT video if missing or frame count differs."""
    need = len(infos)
    have = video_frame_count(args.input_video)
    if have == need:
        print("[AR demo] input video OK: %s (%d frames)" % (args.input_video, have))
        return
    if args.no_autogen:
        raise RuntimeError("--input-video has %d frames but pkl has %d; "
                           "regenerate it (remove --no-autogen)" % (have, need))
    print("[AR demo] input video %s (%d frames) != pkl (%d frames) -> regenerating ..."
          % (args.input_video, have, need))
    os.makedirs(os.path.dirname(os.path.abspath(args.input_video)), exist_ok=True)
    first = cv2.imread(resolve_cam_path(infos[0]))
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(args.input_video, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (w, h))
    for i, info in enumerate(infos):
        p = resolve_cam_path(info)
        img = cv2.imread(p)
        if img is None:
            print("[AR demo] WARN missing frame %s (using first)" % p)
            img = first
        writer.write(img)
    writer.release()
    print("[AR demo] generated %s: %d frames %dx%d" % (args.input_video, need, w, h))


def ensure_front_only_pkl(info_pkl):
    """Build a CAM_FRONT-only info pkl next to the source pkl; return its path."""
    import pickle
    if info_pkl.endswith("_front.pkl"):
        return info_pkl
    dst = info_pkl.replace(".pkl", "_front.pkl")
    if os.path.exists(dst):
        print("[AR demo] front-only pkl exists:", dst)
        return dst
    d = pickle.load(open(info_pkl, "rb"))
    infos = d["infos"] if isinstance(d, dict) and "infos" in d else d
    out = []
    for i in infos:
        j = dict(i)
        j["cams"] = {"CAM_FRONT": i["cams"]["CAM_FRONT"]} \
            if "CAM_FRONT" in i.get("cams", {}) else {}
        out.append(j)
    pickle.dump({"infos": out, "metadata": d.get("metadata", {})}, open(dst, "wb"))
    print("[AR demo] built front-only pkl: %s (%d frames)" % (dst, len(out)))
    return dst


def patch_single_camera():
    """MapTRv2 squeezes [1,1,3,H,W] -> 3D when batch==1 (multi-cam assumption).
    Replace extract_img_feat to reshape instead, preserving the camera dim.
    """
    from projects.mmdet3d_plugin.maptr.detectors import maptrv2 as det_mod
    from mmcv.runner import auto_fp16

    def patched(self, img, img_metas, len_queue=None):
        B = img.size(0)
        if img is not None:
            if img.dim() == 5:
                _, N, C, H, W = img.size()
                img = img.reshape(B * N, C, H, W)   # keep camera dim, no squeeze
            if self.use_grid_mask:
                img = self.grid_mask(img)
            img_feats = self.img_backbone(img)
            if isinstance(img_feats, dict):
                img_feats = list(img_feats.values())
        else:
            return None
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)
        out = []
        for feat in img_feats:
            BN, C, H, W = feat.size()
            if len_queue is not None:
                out.append(feat.view(int(B / len_queue), len_queue, int(BN / B), C, H, W))
            else:
                out.append(feat.view(B, int(BN / B), C, H, W))
        return out

    det_mod.MapTRv2.extract_img_feat = auto_fp16(apply_to=("img"), out_fp32=True)(patched)
    print("[AR demo] patched MapTRv2.extract_img_feat for single camera")


def build_pipeline(args):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader

    cfg = Config.fromfile(args.config)
    if hasattr(cfg, "plugin") and cfg.plugin:
        md = os.path.dirname(cfg.get("plugin_dir") or args.config)
        parts = md.strip("/").split("/")
        mp = parts[0]
        for m in parts[1:]:
            mp = mp + "." + m
        importlib.import_module(mp)

    if args.front_only:
        patch_single_camera()

    tp = cfg.data.test
    tp["ann_file"] = args.info_pkl
    tp.pop("map_ann_file", None)
    tp["test_mode"] = True
    tp.pop("samples_per_gpu", None)

    dataset = build_dataset(tp)
    dataset.is_vis_on_test = False
    loader = build_dataloader(
        dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False,
        shuffle=False, nonshuffler_sampler=cfg.data.nonshuffler_sampler)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model = MMDataParallel(model.cuda(), device_ids=[0])
    model.eval()
    return model, loader


def project_and_draw(img, pts3d, scores, labels, projection, img_shape, args, keep):
    """Project ego-frame BEV points onto camera image and draw polylines."""
    H, W = img.shape[:2]
    ih, iw = img_shape[:2]
    sx, sy = W / float(iw), H / float(ih)
    canvas = img.copy()
    n_drawn = 0
    for idx in np.where(keep)[0]:
        p = pts3d[idx].numpy() if hasattr(pts3d[idx], "numpy") else np.asarray(pts3d[idx])
        # MapTRv2 pts_3d = (m0 lateral, m1 longitudinal[+ = forward]);
        # ego frame = (x forward, y left).  m0+ points right => ego_y = -m0.
        ex = p[:, 1]        # forward  <- m1
        ey = -p[:, 0]       # left     <- -m0
        ph = np.hstack([ex[:, None], ey[:, None],
                        np.zeros((len(p), 1)), np.ones((len(p), 1))])
        pr = (projection @ ph.T).T
        z = pr[:, 2]
        xs = pr[:, 0] / np.where(z == 0, 1e-6, z) * sx
        ys = pr[:, 1] / np.where(z == 0, 1e-6, z) * sy
        valid = (z > 0) & (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        if valid.sum() < 2:
            continue
        cls = int(labels[idx])
        color = CLASS_COLORS[cls % len(CLASS_COLORS)]
        poly = np.stack([xs[valid], ys[valid]], 1).astype(np.int32)
        cv2.polylines(canvas, [poly], False, color, args.line_width, cv2.LINE_AA)
        if args.label:
            name = CLASS_NAMES[cls % len(CLASS_NAMES)]
            cv2.putText(canvas, "%s %.2f" % (name, float(scores[idx])),
                        tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        n_drawn += 1
    return canvas, n_drawn


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.video_as_background:
        # never silently overwrite a user-supplied custom video
        args.no_autogen = True
    if args.front_only:
        args.info_pkl = ensure_front_only_pkl(args.info_pkl)
    infos = load_pkl(args.info_pkl)
    print("[AR demo] config       :", args.config)
    print("[AR demo] checkpoint   :", args.checkpoint)
    print("[AR demo] info pkl     : %s (%d frames)" % (args.info_pkl, len(infos)))
    print("[AR demo] INPUT VIDEO  :", args.input_video)
    print("[AR demo] output video :", args.out)
    print("[AR demo] cam          :", args.cam, "(0=CAM_FRONT)")
    print("[AR demo] video-as-background :", args.video_as_background)
    print("[AR demo] torch.inverse -> CPU fallback enabled")
    ensure_input_video(args, infos)

    bg_cap = None
    if args.video_as_background:
        bg_cap = cv2.VideoCapture(args.input_video)
        if not bg_cap.isOpened():
            raise RuntimeError("cannot open --input-video as background: " + args.input_video)
        print("[AR demo] drawing on --input-video frames")

    model, loader = build_pipeline(args)
    print("[AR demo] model + loader ready")

    writer = None
    frame_idx = 0
    total_drawn = 0
    t0 = time.time()
    with torch.no_grad():
        for data in loader:
            if args.max_frames and frame_idx >= args.max_frames:
                break
            result = model(return_loss=False, rescale=True, **data)
            pb = result[0]["pts_bbox"]
            pts3d = pb["pts_3d"]
            scores = pb["scores_3d"]
            labels = pb["labels_3d"]
            keep = (scores > args.score_thresh).numpy()

            meta = data["img_metas"][0].data[0][0]
            cam = min(args.cam, len(meta["filename"]) - 1)
            # ----- fix: ego-frame BEV -> camera projection -------------
            l2i = np.asarray(meta["lidar2img"][cam])
            l2e = np.asarray(meta["lidar2ego"])
            e2i = l2i @ np.linalg.inv(l2e)
            # -----------------------------------------------------------
            img = None
            if bg_cap is not None:
                ok, frame = bg_cap.read()
                if ok:
                    img = frame
                else:
                    print("[AR demo] WARN input-video ended at frame %d; fallback to pkl image" % frame_idx)
            if img is None:
                img = cv2.imread(resolve_cam_path(infos[frame_idx]))
            if img is None:
                img = cv2.imread(meta["filename"][cam])
            if img is None:
                print("[AR demo] WARN cannot read frame", frame_idx)
                continue
            shape = meta["img_shape"][cam]
            canvas, n_drawn = project_and_draw(img, pts3d, scores, labels,
                                               e2i, shape, args, keep)
            total_drawn += n_drawn

            cv2.putText(canvas, "MapTRv2 AR | frame %d | dets %d/%d" %
                        (frame_idx, n_drawn, int(keep.sum())),
                        (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            if writer is None:
                h, w = canvas.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                         args.fps, (w, h))
                print("[AR demo] output size %dx%d @ %.1f fps" % (w, h, args.fps))
            writer.write(canvas)
            frame_idx += 1
            if frame_idx % 40 == 0:
                print("[AR demo] %d frames, %.1fs elapsed" % (frame_idx, time.time() - t0))

    if writer is not None:
        writer.release()
    if bg_cap is not None:
        bg_cap.release()
    print("[AR demo] DONE: %d frames, avg %.1f projected dets/frame, %.1fs -> %s" %
          (frame_idx, total_drawn / max(frame_idx, 1), time.time() - t0, args.out))


if __name__ == "__main__":
    main()
