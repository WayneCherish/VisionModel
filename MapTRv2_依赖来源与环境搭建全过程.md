# MapTRv2 依赖来源与环境搭建全过程（Windows → WSL → 依赖安装）

> 本文解决一个明确问题：**仓库里的脚本和文档从哪来、依赖什么、如何在空白机器上从零搭出同样的环境。**
> 2026-12-12 补写。所有命令为实测命令，路径为绝对路径；`【Win】` 指 PowerShell / Git Bash，`【WSL】` 指 `UniAD` 发行版内的 bash。
> 仓库内已纳入 MapTRv2 源码副本 `third_party/MapTR/`（913 文件 / 14 MB，`maptrv2` 分支裁剪掉编译产物），但**环境、wheel、权重、数据不入库**，按本文获取。

---

## 1. 依赖来源总表（原库链接）

| 依赖 | 版本 / 分支 | 来源 | 用途 |
|---|---|---|---|
| **MapTRv2 源码** | `maptrv2` 分支 | `https://github.com/hustvl/MapTR.git`；下载用 `https://codeload.github.com/hustvl/MapTR/tar.gz/refs/heads/maptrv2` | 模型定义、dataset/pipeline、config、mmdet3d 插件 |
| mmdetection3d | 随 MapTR 仓库自带副本 | `third_party/MapTR/mmdetection3d/` | `python setup.py develop` 本地安装，版本 0.17.2 |
| PyTorch | `1.9.1+cu111` | `https://download.pytorch.org/whl/cu111/torch-1.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl` | 训练/推理运行时 |
| torchvision | `0.10.1+cu111` | `https://download.pytorch.org/whl/cu111/torchvision-0.10.1%2Bcu111-cp38-cp38-linux_x86_64.whl` | 与 torch 配套 |
| mmcv-full | `1.4.0` | `pip install mmcv-full==1.4.0 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html` | OpenMMLab 基础库，必须匹配 cu111/torch1.9 |
| mmdet / mmseg | `2.14.0` / `0.14.1` | PyPI（阿里云镜像） | 检测框架与分割基础库 |
| timm | `0.9.5` | PyPI | **必须固定版本**，见踩坑 7 |
| shapely | `1.8.5.post1` | PyPI | 地图 GT 几何处理 |
| numba / llvmlite | `0.57.1` / `0.40.1` | PyPI | plugin 依赖，需补 `errors.py` shim |
| av2 | `0.2.1` | PyPI | plugin 无条件导入，**必须 0.2.1** |
| 其他 plugin 依赖 | `networkx==2.8.8`、`nuscenes-devkit`、`plyfile`、`scikit-image`、`tensorboard`、`lyft_dataset_sdk`、`ipython` | PyPI | `projects/mmdet3d_plugin/__init__.py` 无条件导入 |
| CUDA Toolkit | 11.5（Ubuntu 22.04 `nvidia-cuda-toolkit`） | `apt-get install -y nvidia-cuda-toolkit` | **编译**自定义算子需要 nvcc；推理不需要 |
| GCC | 10（`gcc-10` / `g++-10`） | `wsl -d UniAD -u root -- bash -c "apt-get install -y gcc-10 g++-10"` | CUDA 11.5 nvcc 不支持 GCC 11 |
| 主权重 | `maptrv2_nusc_r50_24ep.pth` | MapTR 官方 release / `https://github.com/hustvl/MapTR` README 链接 | 484,938,157 B / 734 tensors |
| nuScenes 数据 | `v1.0-mini` | `https://www.nuscenes.org/download`（需注册） | 404 帧 / 10 scenes |
| 标注 pkl | `nuscenes_map_infos_temporal_mini.pkl` | `https://github.com/hustvl/MapTR/releases/download/dataset_annotation/...` | 官方生成，可直下 |
| 地图 GT（可选） | `map expansion v1.3` | nuScenes 官网 | 仅官方 AP/chamfer 评估需要，demo/AR 不需要 |

> **`main` 分支是 MapTR v1，`maptrv2` 分支才是本文复现对象**。仓库内 `third_party/MapTR/` 即该分支的源码快照。

---

## 2. 上传边界：什么在 Git 里、什么不在

| 类别 | 是否入库 | 原因 / 获取方式 |
|---|---|---|
| 8 份手册 + 1 流程图 + 脚本 + C++ 源码 | ✅ 已入库 | 本次复现的交付物 |
| `third_party/MapTR/` 源码 913 文件 / 14 MB | ✅ 已入库 | 从 WSL `/home/wayne/maptr2_work/third_party/MapTR/` 复制，排除 `__pycache__/*.pyc/*.o/*.so/build/dist` |
| `*.egg` 编译产物 | ❌ | 可从 `projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn/` 重新 `python setup.py build install` |
| conda 环境 `MapTRv2`（6.9 GB） | ❌ | 由本文第 5 节从零重建；环境不可跨机拷贝 |
| `scripts/wheels/`（2.0 GB torch wheel） | ❌ | 由本文 §5.4 的 `curl -C -` 断点续传下载 |
| `ckpts/`（561 MB）、`data/`（493 MB）、`inputs/`（89 MB）、`outputs/`（1.2 GB） | ❌ | 模型/数据资产，按 §6 获取；`.gitignore` 已排除 |

---

## 3. Windows 侧准备（建立操作入口）

### 3.1 确认 WSL 发行版

```powershell
# 【Win-PowerShell】
wsl -l -v
```

预期输出包含 `*   UniAD   Running   2`。本机 WSL 发行版 `UniAD` = Ubuntu 22.04.5 LTS。

### 3.2 VS Code 连接

1. VS Code 安装扩展 `WSL`（Microsoft）。
2. `Ctrl+Shift+P` → `WSL: Connect to WSL using Distro...` → 选 `UniAD`。
3. 左下角显示 `WSL: UniAD` 后，新建终端即为 WSL bash，后续 `【WSL】` 命令直接在里面执行。

### 3.3 Win → WSL 传命令的两个坑（**必须注意**）

**坑 1：变量在 Windows 侧被提前展开**

```bash
# 【Win-GitBash】错误写法：$e 被 Windows shell 展开为空
wsl.exe -d UniAD -- bash -lc 'for e in base MapTR; do echo $e; done'
```

正确做法：把复杂逻辑写进 `.sh` 文件再执行：

```bash
# 【Win-GitBash】
wsl.exe -d UniAD -- bash /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/script.sh
```

**坑 2：Git Bash 错误转换 `/mnt/c/...` 路径**

```bash
# 【Win-GitBash】正确：禁用路径转换
MSYS2_ARG_CONV_EXCL='*' MSYS_NO_PATHCONV=1 wsl.exe -d UniAD -- bash /mnt/c/.../script.sh
```

> **推荐**：直接用 VS Code Remote-WSL Terminal，以上两个问题都不存在。

---

## 4. 工程目录与源码

```bash
# 【WSL】
mkdir -p /home/wayne/maptr2_work/{third_party,ckpts,data/infos,demo,outputs,docs,tests,scripts}
cd /home/wayne/maptr2_work/third_party
```

获取源码（MapTRv2 在 `maptrv2` 分支，main 分支是 v1）：

```bash
# 【WSL】git clone 在本机不稳定（GnuTLS -110），用 codeload 压缩包
curl -L --retry 3 -o /home/wayne/maptr2_work/third_party/maptrv2.tar.gz \
  https://codeload.github.com/hustvl/MapTR/tar.gz/refs/heads/maptrv2
tar -xzf /home/wayne/maptr2_work/third_party/maptrv2.tar.gz -C /home/wayne/maptr2_work/third_party
mv /home/wayne/maptr2_work/third_party/MapTR-maptrv2 /home/wayne/maptr2_work/third_party/MapTR
```

> 若已有本仓库，直接使用仓库内的 `third_party/MapTR/` 副本即可，跳过下载；
> 但编译产物（`*.so` / `*.o` / `__pycache__` / `build/` / `dist/`）被裁剪，需按 §5.6 重新编译。

---

## 5. conda 环境与依赖安装（全过程）

### 5.1 为什么不能克隆旧环境

MapTRv2 依赖 `mmcv.runner`、`samples_per_gpu` 等旧 API，必须 **Python 3.8 + torch 1.9.1 + mmcv-full 1.4.0 + mmdet 2.14**。
原 `MapTR` 环境是 Python 3.10 + torch 2.7.1，与 mmcv-full 1.4.0 不兼容；`conda create --clone MapTR` 方案已验证失败。

### 5.2 新建环境

```bash
# 【WSL】
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda create -n MapTRv2 python=3.8 -y
conda activate MapTRv2
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/
pip config set global.trusted-host mirrors.aliyun.com
```

### 5.3 下载 torch wheel（断点续传，避免 pip 超时）

阿里云镜像虽快，但 pip 下载 2 GB wheel 会 `Read timed out` / `IncompleteRead`，且 pip 不支持断点续传。

```bash
# 【WSL】
mkdir -p /home/wayne/maptr2_work/scripts/wheels
cd /home/wayne/maptr2_work/scripts/wheels
curl -L -C - --retry 10 --retry-delay 3 --retry-all-errors --max-time 1200 \
  -o 'torch-1.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl' \
  'https://download.pytorch.org/whl/cu111/torch-1.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl'
curl -L -C - --retry 10 --retry-delay 3 --retry-all-errors --max-time 600 \
  -o 'torchvision-0.10.1%2Bcu111-cp38-cp38-linux_x86_64.whl' \
  'https://download.pytorch.org/whl/cu111/torchvision-0.10.1%2Bcu111-cp38-cp38-linux_x86_64.whl'
# 注意：不要用 --no-index，否则 typing-extensions 等依赖无法解析
pip install --timeout 120 --retries 10 \
  ./torch-1.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl \
  ./torchvision-0.10.1%2Bcu111-cp38-cp38-linux_x86_64.whl
```

### 5.4 安装 OpenMMLab 与插件依赖

```bash
# 【WSL】
pip install mmcv-full==1.4.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html

# timm 必须固定 0.9.5；1.x 用 torch.fx，torch 1.9 没有该模块
pip install mmdet==2.14.0 mmsegmentation==0.14.1 timm==0.9.5 shapely==1.8.5.post1

# plugin __init__.py 无条件导入这些；av2 必须 0.2.1
pip install numba==0.57.1 llvmlite==0.40.1 networkx==2.8.8 nuscenes-devkit \
  plyfile scikit-image tensorboard lyft_dataset_sdk ipython av2==0.2.1

# numba 0.57 兼容 shim
NUMBA_DIR=$(python -c "import numba,os;print(os.path.dirname(numba.__file__))")
echo "from numba.core.errors import *" > "$NUMBA_DIR/errors.py"

# yapf 必须 0.30.0（mmcv 1.4.0 的 FormatCode(verify=) 依赖旧签名）
pip install yapf==0.30.0
```

### 5.5 安装 CUDA Toolkit 与 GCC 10（编译自定义算子必需）

torch 1.9 自带 CUDA runtime 可推理，但**编译 mmdet3d / GKT 需要 nvcc**。

```bash
# 【Win-PowerShell】非交互终端里 sudo apt 会卡密码，提权到 root 执行
wsl -d UniAD -u root -- bash -c "apt-get update && apt-get install -y nvidia-cuda-toolkit gcc-10 g++-10"
```

```bash
# 【WSL】
nvcc --version     # Ubuntu 22.04 仓库版 = CUDA 11.5
```

> 踩坑：`pip install nvidia-cuda-nvcc-cu11` 只有部分头文件，无 `bin/nvcc` 和 `cuda_runtime_api.h`，此路不通。
> 踩坑：CUDA 11.5 的 nvcc 不支持 GCC 11（Ubuntu 22.04 默认），报 `parameter packs not expanded with '...'`；conda GCC 9 又与系统 CUDA 头文件 sysroot 隔离冲突。**最终方案是系统 GCC 10**。
> 踩坑：`TORCH_CUDA_ARCH_LIST=8.9`（RTX 4080 是 sm_89）报 `Unknown CUDA arch`——torch 1.9 不认识 sm_89；用 **8.6**，生成 PTX 运行时 JIT。

### 5.6 编译 mmdet3d 与 GKT 算子

```bash
# 【WSL】
export CUDA_HOME=/usr TORCH_CUDA_ARCH_LIST=8.6 MMCV_WITH_OPS=1
export CC=/usr/bin/gcc-10 CXX=/usr/bin/g++-10
mkdir -p /tmp/nvcc_ccbin
ln -sf /usr/bin/gcc-10 /tmp/nvcc_ccbin/gcc
ln -sf /usr/bin/g++-10 /tmp/nvcc_ccbin/g++
export PATH="/tmp/nvcc_ccbin:$PATH"   # 让 nvcc 的 -ccbin 命中 gcc 10

cd /home/wayne/maptr2_work/third_party/MapTR/mmdetection3d
python setup.py develop

cd /home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install
```

### 5.7 安装验证

```bash
# 【WSL】
source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2
python - <<'PY'
import torch, mmcv, mmdet, mmseg, mmdet3d
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('mmcv', mmcv.__version__, 'mmdet', mmdet.__version__, 'mmseg', mmseg.__version__)
print('mmdet3d', mmdet3d.__version__)
PY
```

本机实测输出：

```text
torch 1.9.1+cu111 cuda True
mmcv 1.4.0 mmdet 2.14.0 mmseg 0.14.1
mmdet3d 0.17.2
```

> mmdet3d 编译末尾可能报 `tensorboard` 下载超时，属可选依赖，不影响核心算子。

---

## 6. 权重与数据获取

```bash
# 【WSL】主权重：从 MapTR 官方 release 下载后放到
/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth

# 标注 pkl（官方 release，可直下）
cd /home/wayne/maptr2_work/data/infos
for f in nuscenes_map_infos_temporal_train.pkl nuscenes_map_infos_temporal_val.pkl; do
  curl -L --retry 3 -o "$f" \
    "https://github.com/hustvl/MapTR/releases/download/dataset_annotation/$f"
done

# nuScenes v1.0-mini：官网注册后下载，解压到
/home/wayne/bev_mapper/datasets/nuScenes/v1.0-mini/
```

nuScenes 账号在客服手册中已脱敏；真实凭据只存本地 `.local_nuscenes_credentials.md`（`.gitignore` 排除）。

> `model.pretrained.img` 指向的 `ckpts/resnet50-19c8e357.pth` 本机缺失但**不影响推理**：主权重已含全部 backbone 参数。

---

## 7. 最小复现（验证环境搭建是否成功）

```bash
# 【WSL】
source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py \
  --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 \
  --out /home/wayne/maptr2_work/outputs/demo_ar.mp4 \
  --score-thresh 0.3 --fps 10 --label
```

判据：242 帧 / 60.3 s / 平均 6.9 投影检测每帧。若报 `torch.inverse` 的 cuSOLVER 错误，脚本已内置 CPU patch，直接用即可。

---

## 8. 踩坑速查（13 条浓缩版）

| # | 现象 | 处置 |
|---|---|---|
| 1 | Win 侧 `wsl -- bash -lc 'for e in ...'` 变量被展开为空 | 复杂逻辑写进 `.sh` 再执行 |
| 2 | Git Bash 把 `/mnt/c` 转成 `L:/Program Files/Git/mnt/c` | `MSYS2_ARG_CONV_EXCL='*' MSYS_NO_PATHCONV=1` |
| 3 | `git clone` 报 GnuTLS -110 | 用 codeload 压缩包 |
| 4 | `--clone MapTR` 得到 py3.10+torch2.7 | 新建 Python 3.8 环境 |
| 5 | pip 下载 2 GB wheel `IncompleteRead` | `curl -C -` 断点续传 |
| 6 | wheel 安装加 `--no-index` 报缺依赖 | 去掉 `--no-index` |
| 7 | `timm 1.0.30` 报 `torch has no attribute 'fx'` | 固定 `timm==0.9.5` |
| 8 | `CUDA_HOME not set` / `Cuda is not availabel` | 装完整 CUDA Toolkit，`export CUDA_HOME=/usr` |
| 9 | pip nvcc 缺 `cuda_runtime_api.h` | 弃用，改 apt `nvidia-cuda-toolkit` |
| 10 | 非交互终端 `sudo apt` 卡密码 | `wsl -u root -- bash -c "..."` |
| 11 | `Unknown CUDA arch (8.9)` | `TORCH_CUDA_ARCH_LIST=8.6` |
| 12 | GCC 11 报 `parameter packs not expanded` | 系统 GCC 10（`/usr/bin/gcc-10`） |
| 13 | conda GCC 9 与系统 CUDA 头文件冲突 | 弃用 conda gcc，回到系统 GCC 10 |

额外两条（后期验证遇到）：

| # | 现象 | 处置 |
|---|---|---|
| 14 | yapf ≥ 0.40 报 `FormatCode() got an unexpected keyword argument 'verify'` | `pip install yapf==0.30.0` |
| 15 | `torch.inverse` 报 `CUSOLVER_STATUS_INTERNAL_ERROR`（torch1.9 + RTX4080 新驱动） | 脚本内置 CPU patch；见 `runpy_vis_with_inverse_patch.py` / `maptr2_ar_demo.py` |

---

## 9. 与仓库内脚本的对应关系

本仓库根目录的 `wsl_install_*.sh`、`wsl_compile_ops*.sh`、`wsl_setup_dirs.sh`、`wsl_clone_env.sh`、`wsl_fetch_repo.sh` 等就是上述步骤的**逐步探针与安装器**，按文件名顺序留档（详见 `MapTRv2_脚本清单与验证操作顺序.md` §2.1）。环境已建成后它们属于 🗄 一次性历史，不需要重跑；**新机器请按本文第 3~7 节顺序操作**。

---

## 10. 一句话总结

> Windows 负责 VS Code/WSL 入口，WSL 负责一切 Git/conda/编译；源码来自 hustvl/MapTR 的 `maptrv2` 分支（仓库已附快照），环境按 Python 3.8 → torch 1.9.1+cu111 → mmcv-full 1.4.0 → GCC 10 + CUDA 11.5 → mmdet3d/GKT 编译 的顺序重建，权重与数据单独下载，仓库只保存可复现的脚本、文档和源码。
