import sys
import importlib.metadata as md

dist = {}
for d in md.distributions():
    name = d.metadata.get("Name")
    if name:
        dist[name.lower()] = d.version

names = [
    "torch", "torchvision", "torchaudio", "mmcv", "mmdet", "mmseg",
    "mmengine", "nuscenes-devkit", "opencv-python", "numpy", "pyquaternion",
    "pint", "transformers", " shapely".strip(), "scipy", "matplotlib",
    "lyft-contrib", "tensorboard", "h5py",
]
print("python:", sys.version.split()[0])
print("executable:", sys.executable)
print("packages:", {n: dist.get(n, "-") for n in names})
try:
    import torch
    print("torch:", torch.__version__, "cuda_build:", torch.version.cuda)
    print("cuda_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
except Exception as exc:
    print("torch_import_error:", repr(exc))
