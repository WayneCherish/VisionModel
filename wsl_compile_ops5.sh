#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/compile_ops5.log
exec > >(tee -a "$LOG") 2>&1
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2

ENV=/home/wayne/miniconda3/envs/MapTRv2
export CUDA_HOME=/usr
export TORCH_CUDA_ARCH_LIST="8.6"
export CC="$ENV/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$ENV/bin/x86_64-conda-linux-gnu-g++"
unset CPLUS_INCLUDE_PATH C_INCLUDE_PATH
export MMCV_WITH_OPS=1
mkdir -p "$ENV/bin/nvcc_ccbin"
ln -sf "$CC" "$ENV/bin/nvcc_ccbin/gcc"
ln -sf "$CXX" "$ENV/bin/nvcc_ccbin/g++"
export PATH="$ENV/bin/nvcc_ccbin:$ENV/bin:$PATH"

echo "=== symlink CUDA headers into conda env include (compiler default path) ==="
for h in cuda_runtime.h cuda_runtime_api.h cuda.h driver_types.h vector_types.h \
         surface_types.h surface_functions.h texture_types.h texture_functions.h \
         device_types.h host_defines.h builtin_types.h channel_descriptor.h \
         cuda_device_runtime_api.h cuda_fp16.h cuda_fp16.hpp; do
  if [ -f "/usr/include/$h" ] && [ ! -e "$ENV/include/$h" ]; then
    ln -s "/usr/include/$h" "$ENV/include/$h"
  fi
done
# also link cuda subdirectory headers if present
if [ -d /usr/include/cuda ] && [ ! -e "$ENV/include/cuda" ]; then
  ln -s /usr/include/cuda "$ENV/include/cuda"
fi
echo "linked headers:"
ls -la "$ENV/include"/cuda_runtime*.h 2>/dev/null

echo "=== compile mmdetection3d ==="
cd /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d
python setup.py develop 2>&1 | tail -20
python -c "import mmdet3d; print('mmdet3d OK', mmdet3d.__version__)" 2>&1

echo "=== compile GKT op ==="
cd /home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install 2>&1 | tail -15

echo "=== final check ==="
python -c "import torch,mmcv,mmdet,mmseg,mmdet3d,timm; print('ALL OK | torch',torch.__version__,'| mmcv',mmcv.__version__,'| mmdet',mmdet.__version__,'| mmdet3d',mmdet3d.__version__,'| cuda',torch.cuda.is_available())" 2>&1
echo "=== DONE ==="
