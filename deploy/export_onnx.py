#!/usr/bin/env python3
"""
Export MapTRv2 to ONNX (chapter 2.2).  EXPERIMENTAL.

MapTRv2 has NO official export script and contains custom operators
(CustomMSDeformableAttention / LSSTransform).  This script attempts a
standard torch.onnx.export; if it fails on a custom op, that op needs a
TensorRT plugin or a graph substitution.  Results MUST be validated with
dump_model_output.py on the same frame before trusting the engine.

Run (WSL-A, after `pip install onnx==1.12.0 onnxruntime==1.15.1`):
    cd /home/wayne/maptr2_work/third_party/MapTR
    export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
    python /home/wayne/maptr2_work/deploy/export_onnx.py \
      --config /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \
      --checkpoint /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
      --out /home/wayne/maptr2_work/outputs/maptrv2.onnx --opset 13
"""
import argparse
import importlib
import os

import torch

_ORIG_INV = torch.inverse


def _cpu_inverse(x):
    if x.is_cuda and x.shape[-1] <= 8:
        return _ORIG_INV(x.cpu()).to(x.device)
    return _ORIG_INV(x)


torch.inverse = _cpu_inverse


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--opset", type=int, default=13)
    p.add_argument("--H", type=int, default=480)
    p.add_argument("--W", type=int, default=800)
    p.add_argument("--num-cams", type=int, default=6)
    return p.parse_args()


def main():
    args = parse_args()
    from mmcv import Config
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_model

    cfg = Config.fromfile(args.config)
    if getattr(cfg, "plugin", False):
        md = os.path.dirname(cfg.get("plugin_dir") or args.config)
        parts = md.strip("/").split("/")
        mp = parts[0]
        for m in parts[1:]:
            mp = mp + "." + m
        importlib.import_module(mp)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    model.eval().cuda()

    # Dummy input: 6-view stacked images (1, N_cam, 3, H, W), float32 0~1
    dummy = torch.rand(1, args.num_cams, 3, args.H, args.W).cuda()

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, imgs):
            # simple forward path; real inference uses MMDataParallel +
            # img_metas.  If this fails, wrap the specific forward used in
            # dump_model_output.py (build_pipeline) instead.
            return self.m(return_loss=False, rescale=True, img=[imgs])

    wrapped = Wrapper(model)
    print("[export] opset=%d input=(1,%d,3,%d,%d)" %
          (args.opset, args.num_cams, args.H, args.W))
    torch.onnx.export(
        wrapped, (dummy,), args.out,
        input_names=["img"],
        output_names=["pts_3d", "scores_3d", "labels_3d"],
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print("[export] wrote", args.out)

    try:
        import onnx
        m = onnx.load(args.out)
        onnx.checker.check_model(m)
        print("[export] onnx.checker: OK")
    except Exception as e:
        print("[export] onnx.checker unavailable/failed:", e)

    print("[export] NOTE: validate numerics with dump_model_output.py on the SAME frame.")


if __name__ == "__main__":
    main()
