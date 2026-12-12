# -*- coding: utf-8 -*-
"""Wrapper: patch torch.inverse -> CPU, then run official nusc_vis_pred.py.
Usage: python runpy_vis_with_inverse_patch.py <nusc_vis_pred.py> [args...]
"""
import sys
import runpy
import torch

_orig_inverse = torch.inverse

def _cpu_inverse(input, *args, **kwargs):
    # MapTRv2 geometry uses 4x4 matrices; CPU inverse is cheap and avoids
    # cuSOLVER/cusparse incompatibility with torch 1.9 + new driver on RTX 4080.
    if input.is_cuda:
        return _orig_inverse(input.cpu(), *args, **kwargs).to(input.device)
    return _orig_inverse(input, *args, **kwargs)

torch.inverse = _cpu_inverse
print("[PATCH] torch.inverse -> CPU fallback enabled")

script = sys.argv[1]
sys.argv = sys.argv[1:]          # runpy sees script as argv[0]
runpy.run_path(script, run_name="__main__")
