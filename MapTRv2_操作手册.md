# MapTRv2 部署、环境检查与 Demo 复现操作手册

> 目标：在 WSL `UniAD` 发行版中，基于已有 nuScenes 数据集，从零建立 MapTRv2 独立工程，完成环境部署、单元测试、视频 Demo 推理，并具备独立复现能力。
>
> 本手册所有命令按**执行端**标注：
>
> - **【Win-PowerShell】**：Windows 主机 PowerShell（Win+X 打开）
> - **【Win-GitBash】**：Windows Git Bash（VS Code 默认集成终端若选 bash）
> - **【WSL】**：WSL `UniAD` 发行版内的 bash（VS Code Remote-WSL 终端）
> - **【VSCode】**：VS Code 图形界面操作
>
> 删除号 `~~...~~` 表示**已废弃的错误做法/踩坑**，其后紧跟正确做法与原因说明。

---

## 0. 环境拓扑与关键结论（先读）

| 项目           | 实测结果                                                                                                                                      |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| WSL 发行版      | `UniAD`（运行中）、`Ubuntu`（停止）                                                                                                                 |
| nuScenes 路径  | `/home/wayne/bev_mapper/datasets/nuScenes`                                                                                                |
| nuScenes 版本  | **仅 `v1.0-mini`**（10 场景 / 404 帧 / 18538 标注 / 4 张栅格地图 PNG），约 9.5 GB                                                                        |
| 缺失           | `v1.0-trainval`、`v1.0-test`、**矢量地图标注（geojson）**                                                                                           |
| GPU          | RTX 4080 Laptop 12 GB，驱动 610.74，WSL CUDA 可用                                                                                               |
| 原 `MapTR` 环境 | Python 3.10.20 + torch 2.7.1+cu118，CUDA 可用，但**缺 mmcv/mmdet/mmdet3d**                                                                      |
| **版本冲突（关键）** | MapTRv2 官方代码依赖 `mmcv.runner` / `samples_per_gpu` 等旧 API，需 **Python 3.8 + torch 1.9.1 + mmcv-full 1.4.0 + mmdet 2.14**，与 torch 2.7 **不兼容** |
| 决策           | 新建独立环境 `MapTRv2`（Python 3.8），**不改动原 `MapTR` 环境**                                                                                          |

---

## 1. VS Code + WSL 连接（建立操作入口）

### 1.1 安装与连接

1. **【Win-PowerShell】** 确认 WSL 发行版：
   ```powershell
   wsl -l -v
   ```
   预期输出包含 `* UniAD Running 2`。
2. **【VSCode】** 安装扩展 `WSL`（Microsoft），按 `Ctrl+Shift+P` → 输入 `WSL: Connect to WSL using Distro...` → 选择 `UniAD`。
   - 连接成功后，VS Code 左下角显示 `WSL: UniAD`。
   - **【VSCode Terminal】** 新建终端即为 WSL bash，后续所有 **【WSL】** 命令均可在此执行。
3. **【WSL】** 确认工作目录可访问 Windows 侧文件：
   ```bash
   ls /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30
   ```

### 1.2 WSL↔Windows 传命令的坑（重要经验）

> **踩坑记录 1**：在 **【Win-GitBash】** 中直接写  
> ~~`wsl.exe -d UniAD -- bash -lc 'for e in base MapTR; do echo $e; done'`~~  
> 结果 `$e` 被 Windows 侧 shell **提前展开为空**，循环体全部失效。
>
> **正确做法**：把复杂逻辑写进 `.sh` 文件，再用 WSL 执行：
>
> ```bash
> # 【Win-GitBash】
> wsl.exe -d UniAD -- bash /mnt/c/Users/.../script.sh
> ```
>
> **踩坑记录 2**：Git Bash 会把 `/mnt/c/...` 开头的路径错误转换为 `L:/Program Files/Git/mnt/c/...`。  
> **正确做法**：命令前加转换禁用前缀：
>
> ```bash
> # 【Win-GitBash】
> MSYS2_ARG_CONV_EXCL='*' MSYS_NO_PATHCONV=1 wsl.exe -d UniAD -- bash /mnt/c/.../script.sh
> ```
>
> 若使用 **【VSCode Remote-WSL Terminal】** 直接操作，则**不存在**以上两个问题，推荐优先使用。

---

## 2. 环境检查（掌握现状的标准流程）

### 2.1 检查数据集完整性

**【WSL】**

```bash
# 顶层结构
ls -lah ~/bev_mapper/datasets/nuScenes/
# 版本目录（注意：只有 v1.0-mini）
ls -ld ~/bev_mapper/datasets/nuScenes/v1.0-{mini,trainval,test} 2>&1
# 关键 JSON 计数
python3 - <<'PY'
import json
base = "/home/wayne/bev_mapper/datasets/nuScenes/v1.0-mini/"
for fn in ("scene.json", "sample.json", "sample_annotation.json", "map.json"):
    print(fn, len(json.load(open(base + fn))))
PY
# 磁盘占用
du -sh ~/bev_mapper/datasets/nuScenes/{samples,sweeps,maps,can_bus}
```

> 经验：循环里用 `~` + 变量拼接路径易被外层展开干扰，检查存在性时用**显式绝对路径** `ls -ld /home/wayne/...` 更可靠。

### 2.2 检查 conda 环境与依赖

**【WSL】**

```bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda env list
# 逐个环境探测 Python 版本与关键包（脚本化，避免命令行转义）
bash /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/env_probe.sh
```

> 经验：`conda` 未在默认 PATH 中，必须先 `source .../conda.sh`；直接 `conda env list` 会报 `command not found`。

### 2.3 检查 GPU

**【WSL】**

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
```

---

## 3. 独立工程目录建立

**【WSL】**

```bash
mkdir -p ~/maptr2_work/{third_party,ckpts,data/infos,demo,outputs,docs,tests,scripts}
cd ~/maptr2_work/third_party
```

**源码获取**：

> 踩坑记录 3：`git clone https://github.com/hustvl/MapTR.git` 报  
> ~~`GnuTLS recv error (-110): The TLS connection was non-properly terminated.`~~  
> 原因：WSL 直连 GitHub 的 TLS 连接不稳定。
>
> **正确做法**：用 codeload 压缩包下载 `maptrv2` 分支：
>
> ```bash
> # 【WSL】
> cd ~/maptr2_work/third_party
> curl -L --retry 3 -o maptrv2.tar.gz \
>   https://codeload.github.com/hustvl/MapTR/tar.gz/refs/heads/maptrv2
> tar -xzf maptrv2.tar.gz
> mv MapTR-maptrv2 MapTR
> ```
>
> 注意：MapTRv2 代码在 **`maptrv2` 分支**，main 分支是 MapTR v1，务必确认分支。

---


## 4. 环境部署（独立 `MapTRv2` 环境）

> 踩坑记录 4：最初 ~~`conda create -n MapTRv2 --clone MapTR`~~ 克隆出 Python 3.10 + torch 2.7 环境，**无法安装 mmcv-full 1.4.0**（官方 wheel 只到 torch 2.4，且旧 MapTRv2 代码不兼容 torch 2.x API）。  
> **正确做法**：删除克隆环境，按官方版本新建 Python 3.8 环境。

**【WSL】** 完整安装脚本（`~/maptr2_work/scripts/install.sh`，已提供）：

````bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda remove -n MapTRv2 --all -y          # 若之前误建
conda create -n MapTRv2 python=3.8 -y
conda activate MapTRv2

# 国内镜像加速（阿里云 ~5MB/s，官方源 ~0.9MB/s）
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/
pip config set global.trusted-host mirrors.aliyun.com

# PyTorch 1.9.1 + cu111
~~pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 \
  -f https://mirrors.aliyun.com/pytorch-wheels/cu111/~~
> 踩坑记录 5：阿里云镜像虽测速 5 MB/s，但 pip 下载 2 GB wheel 时中途 `Read timed out`，报 `IncompleteRead`。pip 不支持断点续传，失败后全部重来。
>
> **正确做法**：用 `curl -C -` 断点续传下载 wheel，再本地安装：
> ```bash
> # 【WSL】
> cd ~/maptr2_work/scripts/wheels
> curl -L -C - --retry 10 --retry-delay 3 --retry-all-errors --max-time 1200 \
>   -o 'torch-1.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl' \
>   'https://download.pytorch.org/whl/cu111/torch-1.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl'
> curl -L -C - --retry 10 --retry-delay 3 --retry-all-errors --max-time 600 \
>   -o 'torchvision-0.10.1%2Bcu111-cp38-cp38-linux_x86_64.whl' \
>   'https://download.pytorch.org/whl/cu111/torchvision-0.10.1%2Bcu111-cp38-cp38-linux_x86_64.whl'
> ~~pip install --no-index ./torch-...whl ./torchvision-...whl~~
> 踩坑记录 6：`--no-index` 会让 pip 无法解析 `typing-extensions` 等依赖，报 `No matching distribution found for typing-extensions`。
> **正确做法**：去掉 `--no-index`，让 pip 从已配置的镜像拉依赖：
> ```bash
> pip install --timeout 120 --retries 10 \
>   ./torch-1.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl \
>   ./torchvision-0.10.1%2Bcu111-cp38-cp38-linux_x86_64.whl
> ```
> 实测：torch wheel 2.0 GB 用 curl 断点续传约 3 分钟下载完成（~10 MB/s），远快于 pip 直接下载（易超时）。

# mmcv-full 1.4.0（OpenMMLab 官方索引，需匹配 cu111/torch1.9）
pip install mmcv-full==1.4.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html

# mmdet / mmseg / timm / shapely
~~pip install mmdet==2.14.0 mmsegmentation==0.14.1 timm shapely==1.8.5.post1~~
> 踩坑记录 7：不加版本约束会装到 `timm 1.0.30`，其代码用 `@torch.fx.wrap`，而 torch 1.9 无 `torch.fx` 模块，报 `AttributeError: module 'torch' has no attribute 'fx'`。
> **正确做法**：固定 `timm==0.9.5`（SpatialRetrievalAD 项目推荐）：
> ```bash
> pip install mmdet==2.14.0 mmsegmentation==0.14.1 timm==0.9.5 shapely==1.8.5.post1
> ```
>
> **补 mmdet3d 评估/plugin 依赖**（plugin 的 `__init__.py` 无条件导入这些；av2 必须 0.2.1）：
> ```bash
> pip install numba==0.57.1 llvmlite==0.40.1 networkx==2.8.8 nuscenes-devkit \
>   plyfile scikit-image tensorboard lyft_dataset_sdk ipython av2==0.2.1
> NUMBA_DIR=$(python -c "import numba,os;print(os.path.dirname(numba.__file__))")
> echo "from numba.core.errors import *" > "$NUMBA_DIR/errors.py"   # numba 0.57 兼容
> ```

# mmdetection3d（仓库自带副本）
cd ~/maptr2_work/third_party/MapTR/mmdetection3d
python setup.py develop

# GKT 自定义算子
cd ~/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn
python setup.py build install
````

**安装验证（单元测试）**：  
**【WSL】**

```bash
conda activate MapTRv2
python - <<'PY'
import torch, mmcv, mmdet, mmseg, mmdet3d
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('mmcv', mmcv.__version__, 'mmdet', mmdet.__version__, 'mmseg', mmseg.__version__)
print('mmdet3d', mmdet3d.__version__)
PY
```

预期：`torch 1.9.1+cu111 cuda True`、`mmcv 1.4.0`、`mmdet 2.14.0`。

2026年12月9日-11点30分

(base) wayne@Wayne-Alienware:~/maptr2_work$ conda activate MapTRv2

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work$ python - <<'PY'

import torch, mmcv, mmdet, mmseg, mmdet3d

print('torch', torch.**version**, 'cuda', torch.cuda.is_available())

print('mmcv', mmcv.**version**, 'mmdet', mmdet.**version**, 'mmseg', mmseg.**version**)

print('mmdet3d', mmdet3d.**version**)

PY

torch 1.9.1+cu111 cuda True

mmcv 1.4.0 mmdet 2.14.0 mmseg 0.14.1

mmdet3d 0.17.2

> 踩坑记录 8：`python setup.py develop`（mmdet3d）报 `OSError: CUDA_HOME environment variable is not set`；GKT 报 `NotImplementedError: Cuda is not availabel`（拼写错误来自源码）。  
> 原因：WSL 的 torch 1.9 自带 CUDA runtime 可推理，但**编译自定义算子需要 nvcc**，系统无 CUDA Toolkit，`conda search cuda-nvcc=11.1` 也无匹配包。
>
> **正确做法**（轻量方案）：用 pip 安装 nvcc 并设置 `CUDA_HOME`：
>
> ```bash
> pip install nvidia-cuda-nvcc-cu11==11.8.89
> export CUDA_HOME=$(python -c "import nvidia.cuda_nvcc,os;print(os.path.dirname(nvidia.cuda_nvcc.__file__))")
> export TORCH_CUDA_ARCH_LIST="8.9"   # RTX 4080 = Ada Lovelace sm_89
> cd ~/maptr2_work/third_party/MapTR/mmdetection3d && python setup.py develop
> ```
>
> 踩坑记录 9：~~`pip install nvidia-cuda-nvcc-cu11==11.8.89`~~ 方案**不完整**——该 pip 包只含部分头文件，无 `bin/nvcc` 可执行文件，也没有 `cuda_runtime_api.h`，编译时报 `fatal error: cuda_runtime_api.h: No such file or directory`。
>
> **最终正确做法**：安装完整 CUDA Toolkit：
>
> ```bash
> sudo apt-get update
> sudo apt-get install -y nvidia-cuda-toolkit     # Ubuntu 22.04 → CUDA 11.5
> nvcc --version                                  # 验证
> export CUDA_HOME=/usr                           # apt 版头文件在 /usr/include
> export TORCH_CUDA_ARCH_LIST="8.6"               # 见踩坑记录 11
> ```
>
> 踩坑记录 11：设 `TORCH_CUDA_ARCH_LIST="8.9"`（RTX 4080 的 Ada sm_89）编译时报 `ValueError: Unknown CUDA arch (8.9) or GPU not supported`——**torch 1.9 的 cpp_extension 不认识 sm_89**。  
> **正确做法**：设 `TORCH_CUDA_ARCH_LIST="8.6"`（Ampere sm_86，SpatialRetrievalAD 项目对 40 系显卡的推荐值），PyTorch 会生成兼容的 PTX，运行时可在 sm_89 上 JIT 执行。  
> 踩坑记录 12：`TORCH_CUDA_ARCH_LIST=8.6` 后编译报 `/usr/include/c++/11/bits/std_function.h:435: error: parameter packs not expanded with '...'`。  
> 原因：CUDA 11.5 的 nvcc **不支持 GCC 11**（Ubuntu 22.04 默认），官方要求 GCC ≤ 10（SpatialRetrievalAD 用 GCC 9.4）。  
> **正确做法**：conda 安装 GCC 9 并显式指定编译器：
>
> ```bash
> conda install -c conda-forge gcc_linux-64=9.4 gxx_linux-64=9.4 -y
> ```
>
> 踩坑记录 13：conda 的 gcc 9 编译器名是 `x86_64-conda-linux-gnu-gcc`，且其 sysroot 与系统 CUDA 头文件**隔离冲突**（`-isystem conda/include` 导致找不到 `cuda_runtime.h`、`cusparse.h`），改用 `CPLUS_INCLUDE_PATH=/usr/include` 又引发 glibc 头文件重复定义。**此路不通，弃用**。
>
> **最终正确方案**：用系统 GCC 10（CUDA 11.5 官方支持，无 sysroot 隔离）：
>
> ```bash
> # 【Win-PowerShell】以 root 安装 GCC 10
> wsl -d UniAD -u root -- bash -c "apt-get update && apt-get install -y gcc-10 g++-10"
> ```
>
> ```bash
> # 【WSL】编译
> export CUDA_HOME=/usr TORCH_CUDA_ARCH_LIST=8.6 MMCV_WITH_OPS=1
> export CC=/usr/bin/gcc-10 CXX=/usr/bin/g++-10
> mkdir -p /tmp/nvcc_ccbin
> ln -sf /usr/bin/gcc-10 /tmp/nvcc_ccbin/gcc
> ln -sf /usr/bin/g++-10 /tmp/nvcc_ccbin/g++
> export PATH="/tmp/nvcc_ccbin:$PATH"   # 让 nvcc 的 -ccbin 命中 gcc 10
> cd ~/maptr2_work/third_party/MapTR/mmdetection3d && python setup.py develop
> cd ~/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/maptr/modules/ops/geometric_kernel_attn && python setup.py build install
> ```

|   |   |   |   |   |   |
| - | - | - | - | - | - |

|   |   |   |   |   |   |
| - | - | - | - | - | - |

|   |   |   |   |   |   |
| - | - | - | - | - | - |

|   |   |   |   |   |   |
| - | - | - | - | - | - |

|   |   |   |   |   |   |
| - | - | - | - | - | - |

|   |   |   |   |   |   |
| - | - | - | - | - | - |

|   |   |   |   |   |   |
| - | - | - | - | - | - |

> **已验证通过**：`ALL OK | torch 1.9.1+cu111 | mmcv 1.4.0 | mmdet 2.14.0 | mmdet3d 0.17.2 | cuda True`。  
> 注意：mmdet3d 编译末尾可能报 `tensorboard` 下载超时，这是可选依赖，不影响核心算子。  
> 踩坑记录 10：在非交互终端（如 VS Code 远程执行的脚本）中 `sudo apt-get` 会**卡在密码提示**，进程挂起但无输出。  
> 解决：若当前 WSL 用户已配置为免密 sudo 则正常；否则从 **【Win-PowerShell】** 提权到 root 执行：
>
> ```powershell
> wsl -d UniAD -u root -- bash -c "apt-get update && apt-get install -y nvidia-cuda-toolkit"
> ```

---

## 5. 数据准备

### 5.0 nuScenes 官网账号（下载 map expansion / trainval 时用）

> nuscenes.org 注册账号用于增量下载 `Map expansion v1.3` 与 `v1.0-trainval`。
>
> - **邮箱（用户名）**：`<在此填写你的注册邮箱>`
> - **密码**：`<在此填写你的密码>`
>
> 下载入口：<https://www.nuscenes.org/download> → 登录后下载。
>
> **安全提示**：本手册为 Git 版本，已移除明文凭据。你本地的真实账号信息只保存在工作区根目录的 `.local_nuscenes_credentials.md`，该文件已列入 `.gitignore`，不会被提交；WSL 副本同样已脱敏。若需临时给脚本使用，建议改用环境变量避免再次写入明文：
>
> ```bash
> # 【WSL】不落盘的临时用法
> read -rsp "nuscenes password: " NUSC_PW && echo
> export NUSC_USER='<你的注册邮箱>'
> ```

### 5.1 已有数据情况

- 已有：`v1.0-mini`（samples/sweeps/maps PNG/can_bus/v1.0-mini JSON）
- 缺 1：**nuScenes map expansion（矢量地图 geojson）** —— MapTR 训练/评估必需
  - 下载：<https://www.nuscenes.org/nuscenes#download（需注册登录）→> `nuScenes map expansion v1.3`
  - 解压后放到 `~/bev_mapper/datasets/nuScenes/maps/`（与 PNG 同级）
- 缺 2：`v1.0-trainval`（正式训练必需；mini 仅够冒烟测试）

### 5.2 标注 pkl（官方 Release，可直下）

**【WSL】**

```bash
mkdir -p ~/maptr2_work/data/infos
cd ~/maptr2_work/data/infos
for f in nuscenes_map_infos_temporal_train.pkl nuscenes_map_infos_temporal_val.pkl; do
  curl -L --retry 3 -o "$f" \
    "https://github.com/hustvl/MapTR/releases/download/dataset_annotation/$f"
done
ls -lah
```

> 已验证：下载后的 pkl 为 `dict` 结构，`infos` 含 28130 帧、`metadata` 为元信息（train）；val 类似。  
> 验证命令：
>
> ```bash
> python -c "import pickle; d=pickle.load(open('nuscenes_map_infos_temporal_train.pkl','rb')); print(list(d.keys()), len(d['infos']))"
> ```
>
> 经验：官方 pkl 按 `v1.0-trainval` 生成，与 mini 数据不匹配。若只用 mini，需自行运行转换脚本：  
> `python tools/create_data.py nuscenes --root-path ... --version v1.0-mini --extra-tag nuscenes`

### 5.2.1 info pkl 深度解析（是什么 / 格式 / 内容 / 作用 / 自制）★ 2026-12-09

> 本节展开说明贯穿全程的 `.pkl` 文件——它是理解 MapTRv2 数据流的关键，也是最容易踩坑的地方。

#### （1）pkl 是什么

`.pkl` 是 Python **pickle 模块序列化的二进制文件**：把内存里的 Python 对象（dict / list / numpy 数组）原样写到磁盘，加载时 `pickle.load()` 完整还原。它不是数据集、不是权重，而是**数据集的"索引 + 真值预处理结果"**——相当于给每一帧建了一张卡片，写清"图像在哪、车在哪、相机内参是多少、地面真值地图元素是什么"。

**关键坑：pkl 与生成它的 numpy 版本绑定**。用 numpy 2.x（base 环境）生成的 pkl，在 numpy 1.24（MapTRv2 环境）加载会报 `No module named 'numpy._core'`；反之亦然。所以本项目所有 pkl 都必须用 **MapTRv2 环境的 python** 生成/加载。

#### （2）具体格式与内容（实测 dump，mini pkl 2.59 MB）

顶层是 `dict`，只有两个键：

```
dict
├── infos : list[242]       # 每个元素是一帧的 info 字典
└── metadata : dict         # {'version': 'v1.0-trainval'}
```

`infos[i]`（单帧）字段（均为实测）：

| 字段 | 类型/形状 | 作用 |
| --- | --- | --- |
| `token` / `scene_token` | str | 帧 / 场景唯一 ID，用于串联 `prev`/`next` 时序链 |
| `timestamp` | int（微秒） | 帧时间戳 |
| `prev` / `next` | str | 前后帧 token（temporal 模型据此取关联帧） |
| `frame_idx` | int | 场景内帧序号 |
| `map_location` | str | 地图区域（如 `singapore-onenorth`） |
| `ego2global_translation` | list[3] | 自车世界坐标 (x,y,z) |
| `ego2global_rotation` | list[4] | 自车朝向四元数 (w,x,y,z) |
| `lidar2ego_translation` / `rotation` | list[3] / list[4] | 雷达→自车外参（**7.2 悬空 bug 的根源就在这里**） |
| `can_bus` | ndarray(18,) | 车身 CAN 总线状态 |
| `lidar_path` | str | 雷达点云相对路径 `./data/nuscenes/samples/...` |
| `cams` | dict[6] | 6 个相机，每个含 `data_path`、`cam_intrinsic`(3×3)、`sensor2ego_*`、`sensor2lidar_*`、`sample_data_token`、`timestamp` |
| `annotation` | dict[4 类] | **地图 GT 真值**：`divider` / `ped_crossing` / `boundary` / `centerline`，每类是 `list[(K,2)]`（K 个点，坐标 `(m0,m1)`=横向/前向） |
| `sweeps` | list | 累积扫描帧（mini 中为 0，trainval 有值） |

> 实测样例：`infos[0]` 的 `annotation` = divider 4 条、boundary 4 条、centerline 5 条、ped_crossing 0 条；每条线点数不等（2~31）。

#### （3）作用（谁在读它）

| 环节 | 读 pkl 的什么字段 | 说明 |
| --- | --- | --- |
| 训练 / 官方评估 | 全部 info + `annotation` | dataset 用它取图像路径、相机标定、地图 GT |
| 7.0 mini 推理 | `cams` 路径 + 标定 + `annotation` | 走 `vectormap_pipeline`，不读 `map_ann_file` |
| 7.1 可视化 | `annotation`（GT）+ info 标定 | mini 绕行方案正是靠 pkl 里预存 GT 才免下载 map expansion |
| 7.2 AR demo | `cams` 的 `lidar2img`（由标定算出）、`data_path` | 用 `ego2lidar` 修正雷达高度、用 `(m1,-m0)` 修正轴序 |
| `map_ann_file` 生成 | `annotation` | 评估时第一次运行自动从 pkl 的 annotation 汇总成 GT json |

#### （4）自己设置 / 自制 pkl（两种场景）

**场景 A：只有 mini，想从官方 trainval pkl 过滤出 mini 子集**（本项目采用，已验证）
用 `~/maptr2_work/scripts/build_mini_infos.py`：按 `sample.json` 的 token 从 28130 帧过滤出 242 帧，保留 `annotation`。

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2
python ~/maptr2_work/scripts/build_mini_infos.py
# 输出 nuscenes_map_infos_temporal_mini.pkl (2 MB)，要用 MapTRv2 环境跑
```

**场景 B：从原始 nuScenes 数据完整生成 info pkl**（官方标准流程）
需先下载 map expansion geojson（否则 `annotation` 为空），再跑 `create_data.py`：

```bash
conda activate MapTRv2
cd ~/maptr2_work/third_party/MapTR
python tools/create_data.py nuscenes \
  --root-path /home/wayne/bev_mapper/datasets/nuScenes \
  --out-dir ./data \
  --extra-tag nuscenes \
  --version v1.0-mini
```

自制关键检查点：
1. 用 **MapTRv2 环境**的 python（numpy 1.24），否则反序列化报错；
2. `data_path` 前缀是 `./data/nuscenes/`，拼真实路径前要剥离，否则重复拼接误报文件缺失（见第 10 章）；
3. 换数据集后若用了 `map_ann_file`，要删旧 json 重新生成，避免静默复用过期 GT；
4. 校验：`python -c "import pickle; d=pickle.load(open('X.pkl','rb')); print(len(d['infos']), list(d['infos'][0].keys()))"`。

### 5.3 符号链接数据到工作目录

**【WSL】**

```bash
ln -s /home/wayne/bev_mapper/datasets/nuScenes ~/maptr2_work/data/nuscenes
ln -s /home/wayne/bev_mapper/datasets/nuScenes/can_bus ~/maptr2_work/data/can_bus
```

---

## 6. 预训练权重获取

> **关键网络事实（实测）**：Google Drive 在 **Windows 端可直连**（`curl` 返回 `HTTP 303` → 重定向正常），  
> 但在 **WSL UniAD 内不可达**（`HTTP 000`，`errno 101 Network is unreachable`）。  
> 经实测，代理端口 `57642`（Win 环境变量注入）与 `7897` 从 WSL 侧均不通；**必须由 Win 端下载后传入 WSL**。  
> 权重链接（MapTRv2 R50 24ep，mAP 61.4，文件大小 484,938,157 字节 ≈ 463 MB）：  
> `https://drive.google.com/file/d/1AmQ3fT-J-MM4B8kh_9Gm2G5guM92Agww/view`

**方案 A（推荐，Win 端 curl 直链下载 → 传入 WSL）**：

1. **【Win-PowerShell / Win-GitBash】** 用 `confirm=t` 直链下载（绕过 Google Drive 大文件确认页）：
   ```powershell
   $fid='1AmQ3fT-J-MM4B8kh_9Gm2G5guM92Agww'
   $url="https://drive.usercontent.google.com/download?id=$fid&export=download&confirm=t"
   curl.exe -L -C - --retry 5 -o "$env:USERPROFILE\Downloads\maptrv2_nusc_r50_24ep.pth" $url
   ```
   > 关键：`drive.usercontent.google.com` + `confirm=t` 直接返回 `application/octet-stream`；  
   > 若用 `drive.google.com/uc?...` 会先返回 HTML 确认页（`Content-Type: text/html`），导致下载到假文件。  
   > `-C -` 支持断点续传，中断后重跑同一命令即可继续。
2. **【WSL】** 校验大小并复制到工作目录：
   ```bash
   stat -c %s /mnt/c/Users/<user>/Downloads/maptrv2_nusc_r50_24ep.pth   # 应 = 484938157
   cp /mnt/c/Users/<user>/Downloads/maptrv2_nusc_r50_24ep.pth ~/maptr2_work/ckpts/
   ```

2026年12月9日-11点32分

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work$ ls ./ckpts/

maptrv2_nusc_r50_24ep.pth

resnet50-19c8e357.pth

**方案 B（WSL 内 gdown，实测失败，仅作记录）**：  
**【WSL】**

```bash
conda activate MapTRv2
pip install gdown
gdown --id 1AmQ3fT-J-MM4B8kh_9Gm2G5guM92Agww -O ~/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth
```

> 实测结果：`errno 101 Network is unreachable`，WSL 网络层无法访问 Google Drive，不要在此浪费时间。

**ResNet50 backbone 预训练权重**（PyTorch 官方源可达）：  
**【WSL】**

```bash
cd ~/maptr2_work/ckpts
wget https://download.pytorch.org/models/resnet50-19c8e357.pth
```

---

## **<u>*7. 运行 Demo（单元测试 + 推理验证）*</u>**


### 7.0 用现有 mini 数据直接推理（已实测跑通，无需下载 trainval / map expansion）

**核心结论**：官方 `nusc_vis_pred.py` 需要 `map_ann_file` 和完整 trainval，但**推理本身只依赖 `img` + `img_metas`**。  
数据集类 `CustomNuScenesOfflineLocalMapDataset.prepare_test_data()` 仅在 `is_vis_on_test=True` 时才调用  
`vectormap_pipeline`（需要地图标注）。因此把该标志设为 `False` 即可绕过地图依赖；  
地图 GT 已预存在下载的 info pkl 的 `annotation` 字段中，无需 map expansion 的 geojson。

**四个关键障碍及解法（均已验证）**：

1. mini 404 帧中仅 **242 帧**在全量 trainval pkl 内有对应 info（含地图 GT）→ 过滤生成 mini pkl。
2. pkl 路径是 `./data/nuscenes/samples/...`，需在仓库根建符号链接铺到 mini 数据。
3. pkl 必须由 **MapTRv2 环境（numpy 1.24）**&#x751F;成，否则报 `No module named 'numpy._core'`（base 环境 numpy 2.x 不兼容）。
4. torch 1.9.1 自带 cuSOLVER 11.1 与 RTX 4080 新驱动不兼容，`torch.inverse` 报 `CUSOLVER_STATUS_INTERNAL_ERROR`  
   → monkeypatch 让 4x4 小矩阵 inverse 走 CPU（开销可忽略）。

**【WSL】可执行脚本**（**全部位于 `~/maptr2_work/scripts/`，不在 `~` 根目录**）：

```bash
conda activate MapTRv2
cd ~/maptr2_work
# ① 从全量 pkl 过滤 mini 帧（用 MapTRv2 环境）
python ~/maptr2_work/scripts/build_mini_infos.py
# ② 铺数据符号链接
bash ~/maptr2_work/scripts/link_mini_data.sh
# ③ 跑真实推理（含 inverse→CPU patch）
bash ~/maptr2_work/scripts/wsl_run_mini_inference2.sh
```

2026年12月9日-13点18分

(MapTRv2) wayne@Wayne-Alienware:~~/maptr2_work/third_party/MapTR$ cd ~/maptr2_work      
(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work$ python /maptr2_work/scripts/build_mini_infos.py  
full infos: 28130 -> mini-matching: 242  
sample cam paths exist: 60 miss: 0  
wrote: /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl 2 MB  
(MapTRv2) wayne@Wayne-Alienware:/maptr2_work$ bash ~/maptr2_work/scripts/link_mini_data.sh      
=== verify ===      
lrwxrwxrwx 1 wayne wayne      48 Dec  6 10:37 /home/wayne/maptr2_work/data/nuscenes/can_bus -> /home/wayne/bev_mapper/datasets/nuScenes/can_bus      
lrwxrwxrwx 1 wayne wayne      45 Dec  6 10:37 /home/wayne/maptr2_work/data/nuscenes/maps -> /home/wayne/bev_mapper/datasets/nuScenes/maps      
-rw-r--r-- 1 wayne wayne 2590445 Dec  9 13:17 /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl      
lrwxrwxrwx 1 wayne wayne      48 Dec  6 10:37 /home/wayne/maptr2_work/data/nuscenes/samples -> /home/wayne/bev_mapper/datasets/nuScenes/samples      
lrwxrwxrwx 1 wayne wayne      47 Dec  6 10:37 /home/wayne/maptr2_work/data/nuscenes/sweeps -> /home/wayne/bev_mapper/datasets/nuScenes/sweeps      
lrwxrwxrwx 1 wayne wayne      50 Dec  6 10:37 /home/wayne/maptr2_work/data/nuscenes/v1.0-mini -> /home/wayne/bev_mapper/datasets/nuScenes/v1.0-mini      
=== cam path test ===      
cam files exist: 60  missing: 0      
(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work$ bash /maptr2_work/scripts/wsl_run_mini_inference2.sh  
=== run mini inference (inverse->CPU patch) ===  
/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/core/evaluation/kitti_utils/eval.py:9: NumbaDeprecationWarning: The 'nopython' keyword argument was not supplied to the 'numba.jit' decorator. The implicit default value for this argument is currently False, but it will be changed to True in Numba 0.59.0. See <https://numba.readthedocs.io/en/stable/reference/deprecation.html#deprecation-of-object-mode-fall-back-behaviour-when-using-jit> for details.  
def get_thresholds(scores: np.ndarray, num_gt, num_sample_pts=41):  
/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/core/bbox/box_np_ops.py:786: NumbaDeprecationWarning: The 'nopython' keyword argument was not supplied to the 'numba.jit' decorator. The implicit default value for this argument is currently False, but it will be changed to True in Numba 0.59.0. See <https://numba.readthedocs.io/en/stable/reference/deprecation.html#deprecation-of-object-mode-fall-back-behaviour-when-using-jit> for details.  
def points_in_convex_polygon_jit(points, polygon, clockwise=True):  
/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:341: UserWarning: The arguments `feedforward_channels` in BaseTransformerLayer has been deprecated, now you should set `feedforward_channels` and other FFN related arguments to a dict named `ffn_cfgs`.  
warnings.warn(  
/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:341: UserWarning: The arguments `ffn_dropout` in BaseTransformerLayer has been deprecated, now you should set `ffn_drop` and other FFN related arguments to a dict named `ffn_cfgs`.  
warnings.warn(  
/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:341: UserWarning: The arguments `ffn_num_fcs` in BaseTransformerLayer has been deprecated, now you should set `num_fcs` and other FFN related arguments to a dict named `ffn_cfgs`.  
warnings.warn(  
/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:92: UserWarning: The arguments `dropout` in MultiheadAttention has been deprecated, now you can separately set `attn_drop`(float), proj_drop(float), and `dropout_layer`(dict)  
warnings.warn('The arguments `dropout` in MultiheadAttention '  
/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/torch/*tensor.py:575: UserWarning: floor_divide is deprecated, and will be removed in a future version of pytorch. It currently rounds toward 0 (like the 'trunc' function NOT 'floor'). This results in incorrect rounding for negative values.  
To keep the current behavior, use torch.div(a, b, rounding_mode='trunc'), or for actual floor division, use torch.div(a, b, rounding_mode='floor'). (Triggered internally at  ../aten/src/ATen/native/BinaryOps.cpp:467.)  
return torch.floor_divide(self, other)  
/home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/core/bbox/coders/nms_free_coder.py:266: UserWarning: To copy construct from a tensor, it is recommended to use sourceTensor.clone().detach() or sourceTensor.clone().detach().requires_grad*(True), rather than torch.tensor(sourceTensor).  
self.post_center_range = torch.tensor(  
[patch] torch.inverse -> CPU fallback (small matrices)  
[INFO] mini test dataset size: 242  
WARNING!!!!, Only can be used for obtain inference speed!!!!  
load checkpoint from local path: /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth  
[OK] model + checkpoint ready  
frame 0: dets=50, score 0.0090.976, classes={'divider': 27, 'ped_crossing': 1, 'boundary': 22}  
[OK] frame 0 inference done  
frame 1: dets=50, score 0.017~~0.969, classes={'divider': 29, 'ped_crossing': 1, 'boundary': 20}  
[OK] frame 1 inference done  
frame 2: dets=50, score 0.016~0.974, classes={'divider': 27, 'ped_crossing': 3, 'boundary': 20}  
[OK] frame 2 inference done  
[DONE] ran 3 frames with REAL checkpoint on mini data  
=== END ===

**实测输出**（mini 242 帧，取前 3 帧，真实权重 `maptrv2_nusc_r50_24ep.pth`）：

```
frame 0: dets=50, score 0.009~0.976, classes={'divider': 27, 'ped_crossing': 1, 'boundary': 22}
frame 1: dets=50, score 0.017~0.969, classes={'divider': 29, 'ped_crossing': 1, 'boundary': 20}
frame 2: dets=50, score 0.016~0.974, classes={'divider': 27, 'ped_crossing': 3, 'boundary': 20}
[DONE] ran 3 frames with REAL checkpoint on mini data
结果张量: scores_3d[50], labels_3d[50], pts_3d[50,20,2]（每元素 20 点折线）
```

> 这证明：**当前 mini 数据已能输出矢量地图检测目标**（车道分隔线/人行横道/道路边界），  
> 无需下载任何额外数据包即可完成 demo 验证、后处理对接与单元测试。

#### 实测差异分析与命令修正（2026-12-09 11:36 用户实跑 vs 手册原版）

> 用户按手册原命令实跑，发现 5 处差异。其中 3 处是**脚本自身缺陷**（本次已修复并同步），  
> 2 处是**手册路径/表述错误**（本节已修正）。逐条如下：

| # | 用户实测现象                                                                               | 根因                                                                                          | 处理                                                |
| - | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| 1 | `python ~/build_mini_infos.py` → `can't open file '/home/wayne/build_mini_infos.py'` | 脚本实际在 `~/maptr2_work/scripts/`，手册漏写路径                                                       | ✅ 本版命令已补全为 `~/maptr2_work/scripts/xxx.py`         |
| 2 | `sample cam paths exist: 0 miss: 30`                                                 | 脚本把 pkl 里的 `./data/nuscenes/samples/...` 直接拼到数据集根，多出一层 `data/nuscenes/`，属**误报**；实际 60 个文件都在 | ✅ 已修脚本：剥离 `./data/nuscenes/` 前缀，现输出 `60 miss: 0`  |
| 3 | `here-document at line 34 delimited by end-of-file (wanted 'PY')`                    | `link_mini_data.sh` 写了两个 `<<'PY'` 却只有一个结束符                                                  | ✅ 已修脚本：改单 here-doc + 显式 `MapTRv2/bin/python`，警告消失 |
| 4 | `frame 0 key=pts_bbox n=4` 但 `det_groups=0`                                          | 统计逻辑只认 list/tuple，而 `pts_bbox` 是 dict（含 `scores_3d` 等张量），误报"0 个检测"                          | ✅ 已修脚本：直接读 `scores_3d`，现输出 `dets=50` + 类别分布       |
| 5 | 手册原写 `divider 27/ped 1/boundary 22`，但推理脚本输出对不上                                       | 那组数字来自 `inspect_det_results.py`（另一个脚本），与推理脚本输出混写                                            | ✅ 已统一为推理脚本自身的输出格式                                 |

> **经验**：`~~/maptr2_work/...`（双波浪号）在 bash 中等价于 `~/maptr2_work/...`，用户实跑中的  
> `~~/` 写法可正常工作，但为可读性统一用单 `~/`。所有脚本的权威位置是 `~/maptr2_work/scripts/`。

2026年12月9日-11点36分-abandon

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work$ python ~/build_mini_infos.py

python: can't open file '/home/wayne/build_mini_infos.py': [Errno 2] No such file or directory

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work$ python ~~/maptr2_work/scripts/build_mini_infos

.py

full infos: 28130 -> mini-matching: 242

sample cam paths exist: 0 miss: 30

wrote: /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl 2 MB

(MapTRv2) wayne@Wayne-Alienware:~~/maptr2_work$ bash ~/maptr2_work/scripts/link_mini_data.sh

=== verify ===

lrwxrwxrwx 1 wayne wayne      48 Dec  6 10:37 /home/wayne/maptr2_work/data/nuscenes/can_bus -> /home/wayne/bev_mapper/datasets/nuScenes/can_bus

lrwxrwxrwx 1 wayne wayne      45 Dec  6 10:37 /home/wayne/maptr2_work/data/nuscenes/maps -> /home/wayne/bev_mapper/datasets/nuScenes/maps

-rw-r--r-- 1 wayne wayne 2590445 Dec  9 11:35 /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl

lrwxrwxrwx 1 wayne wayne      48 Dec  6 10:37 /home/wayne/maptr2_work/data/nuscenes/samples -> /home/wayne/bev_mapper/datasets/nuScenes/samples

lrwxrwxrwx 1 wayne wayne      47 Dec  6 10:37 /home/wayne/maptr2_work/data/nuscenes/sweeps -> /home/wayne/bev_mapper/datasets/nuScenes/sweeps

lrwxrwxrwx 1 wayne wayne      50 Dec  6 10:37 /home/wayne/maptr2_work/data/nuscenes/v1.0-mini -> /home/wayne/bev_mapper/datasets/nuScenes/v1.0-mini

=== cam path test ===

/home/wayne/maptr2_work/scripts/link_mini_data.sh: line 34: warning: here-document at line 34 delimited by end-of-file (wanted \`PY')

cam files exist: 60  missing: 0

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work$ bash ~/maptr2_work/scripts/wsl_run_mini_inference2.sh

=== run mini inference (inverse->CPU patch) ===

/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/core/evaluation/kitti_utils/eval.py:9: NumbaDeprecationWarning: The 'nopython' keyword argument was not supplied to the 'numba.jit' decorator. The implicit default value for this argument is currently False, but it will be changed to True in Numba 0.59.0. See <https://numba.readthedocs.io/en/stable/reference/deprecation.html#deprecation-of-object-mode-fall-back-behaviour-when-using-jit> for details.

def get_thresholds(scores: np.ndarray, num_gt, num_sample_pts=41):

/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/core/bbox/box_np_ops.py:786: NumbaDeprecationWarning: The 'nopython' keyword argument was not supplied to the 'numba.jit' decorator. The implicit default value for this argument is currently False, but it will be changed to True in Numba 0.59.0. See <https://numba.readthedocs.io/en/stable/reference/deprecation.html#deprecation-of-object-mode-fall-back-behaviour-when-using-jit> for details.

def points_in_convex_polygon_jit(points, polygon, clockwise=True):

/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:341: UserWarning: The arguments `feedforward_channels` in BaseTransformerLayer has been deprecated, now you should set `feedforward_channels` and other FFN related arguments to a dict named `ffn_cfgs`.

warnings.warn(

/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:341: UserWarning: The arguments `ffn_dropout` in BaseTransformerLayer has been deprecated, now you should set `ffn_drop` and other FFN related arguments to a dict named `ffn_cfgs`.

warnings.warn(

/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:341: UserWarning: The arguments `ffn_num_fcs` in BaseTransformerLayer has been deprecated, now you should set `num_fcs` and other FFN related arguments to a dict named `ffn_cfgs`.

warnings.warn(

/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:92: UserWarning: The arguments `dropout` in MultiheadAttention has been deprecated, now you can separately set `attn_drop`(float), proj_drop(float), and `dropout_layer`(dict)

warnings.warn('The arguments `dropout` in MultiheadAttention '

/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/torch/*tensor.py:575: UserWarning: floor_divide is deprecated, and will be removed in a future version of pytorch. It currently rounds toward 0 (like the 'trunc' function NOT 'floor'). This results in incorrect rounding for negative values.

To keep the current behavior, use torch.div(a, b, rounding_mode='trunc'), or for actual floor division, use torch.div(a, b, rounding_mode='floor'). (Triggered internally at  ../aten/src/ATen/native/BinaryOps.cpp:467.)

return torch.floor_divide(self, other)

/home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/core/bbox/coders/nms_free_coder.py:266: UserWarning: To copy construct from a tensor, it is recommended to use sourceTensor.clone().detach() or sourceTensor.clone().detach().requires_grad*(True), rather than torch.tensor(sourceTensor).

self.post_center_range = torch.tensor(

[patch] torch.inverse -> CPU fallback (small matrices)

[INFO] mini test dataset size: 242

WARNING!!!!, Only can be used for obtain inference speed!!!!

load checkpoint from local path: /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth

[OK] model + checkpoint ready

frame 0 key=pts_bbox n=4

[OK] frame 0 inference done, det_groups=0

frame 1 key=pts_bbox n=4

[OK] frame 1 inference done, det_groups=0

frame 2 key=pts_bbox n=4

[OK] frame 2 inference done, det_groups=0

[DONE] ran 3 frames with REAL checkpoint on mini data

=== END ===


### 7.1 官方可视化脚本（nuScenes 数据）

> **适用前提**：此脚本需 `map_ann_file` + 完整 trainval info pkl，**当前 mini 数据跑不通**（缺 map expansion geojson）。  
> 若要在 mini 上看真实检测结果，请用 **7.0 节**流程（已实测可行）。本节供补全 trainval 后使用。

#### 唯一执行命令（照抄即可，无变量、无二选一）

脚本在 `tools/maptrv2/` 子目录，但**必须在仓库根运行**（脚本写死 `from projects.mmdet3d_plugin...`，`projects/` 包只在仓库根）。下面这一套命令**全部用字面绝对路径**，不依赖 `$PWD`、不依赖你当前在哪个目录，**从任何目录原样复制执行都对**：

```bash
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
[找不到文件，见后面的步骤，走mini方案]python tools/maptrv2/nusc_vis_pred.py \
  /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \
  /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --show-dir /home/wayne/maptr2_work/outputs/vis_pred \
  --score-thresh 0.3]
```

- 前三行 preparation（activate / cd / export）按顺序执行，第 4 行才是推理。
- `PYTHONPATH` 直接写死仓库根路径，**不要用 `$PWD`**——你当时正站在 `tools/maptrv2/`，`export PYTHONPATH="$PWD:$PYTHONPATH"` 会把错目录加进去。
- 参数顺序（脚本 `parse_args()`）：位置参数 ① config、② checkpoint；可选 `--score-thresh`（默认 0.4）、`--show-dir`、`--show-cam`、`--gt-format`。
- `--show-dir` 无需预先创建（脚本第 148 行 `mmcv.mkdir_or_exist()` 自动建）。

> **shell 基础**：查看变量值要写 `echo $REPO`（带 `$`）；写 `echo REPO` 只会打印字面文字 `REPO`，不代表变量没设置。本套命令已不含变量，无需再验证。

2026年12月9日（用户实测：曾在此目录用变量方式，因 `$PWD` 指向子目录 + `echo` 漏写 `$` 造成困惑；已用上面无变量版取代）

```
(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work/third_party/MapTR/tools/maptrv2$ echo $REPO
REPO                          ← 漏写 $，只打印字面量，并非变量未设置
(MapTRv2) .../tools/maptrv2$ echo PYTHONPATH
PYTHONPATH                    ← 同上
(MapTRv2) .../tools/maptrv2$ export PYTHONPATH="$PWD:$PYTHONPATH"
                              ← 此时 $PWD 是 tools/maptrv2（错目录），故弃用 $PWD 写法
```

---

2026年12月9日

(MapTRv2) wayne@Wayne-Alienware:~~/maptr2_work/third_party/MapTR/tools/maptrv2$ echo PYTHONPATH

PYTHONPATH

(MapTRv2) wayne@Wayne-Alienware:~~/maptr2_work/third_party/MapTR/tools/maptrv2$echo$PYTHONPATH  
/home/wayne/maptr2_work/third_party/MapTR/tools/maptrv2:/home/wayne/maptr2_work/third_party/MapTR/tools/maptrv2:  
(MapTRv2) wayne@Wayne-Alienware:~~/maptr2_work/third_party/MapTR/tools/maptrv2$echo$REPO  
/home/wayne/maptr2_work/third_party/MapTR  
(MapTRv2) wayne@Wayne-Alienware:~~/maptr2_work/third_party/MapTR/tools/maptrv2$cd$REPO  
(MapTRv2) wayne@Wayne-Alienware:~~/maptr2_work/third_party/MapTR$echo$PYTHONPATH  
/home/wayne/maptr2_work/third_party/MapTR/tools/maptrv2:/home/wayne/maptr2_work/third_party/MapTR/tools/maptrv2:  
(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work/third_party/MapTR$ export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR

(MapTRv2) wayne@Wayne-Alienware:~~/maptr2_work/third_party/MapTR$echo$PYTHONPATH

/home/wayne/maptr2_work/third_party/MapTR

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work/third_party/MapTR$ python tools/maptrv2/nusc_vis_pred.py  
/home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py  
/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth  
--show-dir /home/wayne/maptr2_work/outputs/vis_pred  
--score-thresh 0.3

/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/core/evaluation/kitti_utils/eval.py:9: NumbaDeprecationWarning: The 'nopython' keyword argument was not supplied to the 'numba.jit' decorator. The implicit default value for this argument is currently False, but it will be changed to True in Numba 0.59.0. See <https://numba.readthedocs.io/en/stable/reference/deprecation.html#deprecation-of-object-mode-fall-back-behaviour-when-using-jit> for details.

def get_thresholds(scores: np.ndarray, num_gt, num_sample_pts=41):

/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/core/bbox/box_np_ops.py:786: NumbaDeprecationWarning: The 'nopython' keyword argument was not supplied to the 'numba.jit' decorator. The implicit default value for this argument is currently False, but it will be changed to True in Numba 0.59.0. See <https://numba.readthedocs.io/en/stable/reference/deprecation.html#deprecation-of-object-mode-fall-back-behaviour-when-using-jit> for details.

def points_in_convex_polygon_jit(points, polygon, clockwise=True):

projects.mmdet3d_plugin

2026-12-09 13:00:27,943 - mmdet3d - INFO - DONE create vis_pred dir: /home/wayne/maptr2_work/outputs/vis_pred

Traceback (most recent call last):

File "/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/utils/registry.py", line 52, in build_from_cfg

return obj_cls(\*\*args)

File "/home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py", line 1050, in **init**

super().**init**(\*args, \*\*kwargs)

File "/home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/datasets/nuscenes_dataset.py", line 26, in **init**

super().**init**(\*args, \*\*kwargs)

File "/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/datasets/nuscenes_dataset.py", line 129, in **init**

super().**init**(

File "/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/datasets/custom_3d.py", line 64, in **init**

self.data_infos = self.load_annotations(self.ann_file)

File "/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/datasets/nuscenes_dataset.py", line 185, in load_annotations

data = mmcv.load(ann_file)

File "/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/fileio/io.py", line 60, in load

with BytesIO(file_client.get(file)) as f:

File "/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/fileio/file_client.py", line 992, in get

return self.client.get(filepath)

File "/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/fileio/file_client.py", line 517, in get

with open(filepath, 'rb') as f:

FileNotFoundError: [Errno 2] No such file or directory: 'data/nuscenes/nuscenes_map_infos_temporal_val.pkl'

During handling of the above exception, another exception occurred:

Traceback (most recent call last):

File "tools/maptrv2/nusc_vis_pred.py", line 391, in <module>

main()

File "tools/maptrv2/nusc_vis_pred.py", line 154, in main

dataset = build_dataset(cfg.data.test)

File "/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/datasets/builder.py", line 41, in build_dataset

dataset = build_from_cfg(cfg, DATASETS, default_args)

File "/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/utils/registry.py", line 55, in build_from_cfg

raise type(e)(f'{obj_cls.**name**}: {e}')

FileNotFoundError: CustomNuScenesOfflineLocalMapDataset: [Errno 2] No such file or directory: 'data/nuscenes/nuscenes_map_infos_temporal_val.pkl'

---

**另一个必装兼容项（实测踩坑）**：`pip install yapf==0.30.0`。

> 若 yapf ≥ 0.40，脚本会在 `cfg.dump()` 处报 `TypeError: FormatCode() got an unexpected keyword argument 'verify'`。mmcv 1.4.0 依赖 yapf 0.30 的 `verify` 参数；**<u>*本次环境原装 0.43.0，已降级为 0.30.0。*</u>**

#### `nuscenes_map_infos_temporal_val.pkl` 缺失：影响哪些验证？（2026-12-09 实测厘清）

从仓库根执行上面的命令，路径/plugin/配置/`cfg.dump` 全通过，最终停在：

```
FileNotFoundError: ... 'data/nuscenes/nuscenes_map_infos_temporal_val.pkl'
```

2026年12月9日-13点32分-出图并合成了视频

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work$ cd /home/wayne/maptr2_work/third_party/MapTR

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work/third_party/MapTR$ export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work/third_party/MapTR$ python tools/maptrv2/nusc_vis_pred.py \

/home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \

/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \

--show-dir /home/wayne/maptr2_work/outputs/vis_pred \

--score-thresh 0.3

/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/core/evaluation/kitti_utils/eval.py:9: NumbaDeprecationWarning: The 'nopython' keyword argument was not supplied to the 'numba.jit' decorator. The implicit default value for this argument is currently False, but it will be changed to True in Numba 0.59.0. See <https://numba.readthedocs.io/en/stable/reference/deprecation.html#deprecation-of-object-mode-fall-back-behaviour-when-using-jit> for details.

def get_thresholds(scores: np.ndarray, num_gt, num_sample_pts=41):

/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/core/bbox/box_np_ops.py:786: NumbaDeprecationWarning: The 'nopython' keyword argument was not supplied to the 'numba.jit' decorator. The implicit default value for this argument is currently False, but it will be changed to True in Numba 0.59.0. See <https://numba.readthedocs.io/en/stable/reference/deprecation.html#deprecation-of-object-mode-fall-back-behaviour-when-using-jit> for details.

def points_in_convex_polygon_jit(points, polygon, clockwise=True):

projects.mmdet3d_plugin

2026-12-09 13:20:01,178 - mmdet3d - INFO - DONE create vis_pred dir: /home/wayne/maptr2_work/outputs/vis_pred

Traceback (most recent call last):

File "/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/utils/registry.py", line 52, in build_from_cfg

return obj_cls(\*\*args)

File "/home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py", line 1050, in \_\_init\__

super().*\_init\_*(\*args, \*\*kwargs)

File "/home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/datasets/nuscenes_dataset.py", line 26, in \_\_init\__

super().*\_init\_*(\*args, \*\*kwargs)

File "/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/datasets/nuscenes_dataset.py", line 129, in \_\_init\__

super().*\_init\_*(

File "/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/datasets/custom_3d.py", line 64, in \_\_init\__

self.data_infos = self.load_annotations(self.ann_file)

File "/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/datasets/nuscenes_dataset.py", line 185, in load_annotations

data = mmcv.load(ann_file)

File "/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/fileio/io.py", line 60, in load

with BytesIO(file_client.get(file)) as f:

File "/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/fileio/file_client.py", line 992, in get

return self.client.get(filepath)

File "/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/fileio/file_client.py", line 517, in get

with open(filepath, 'rb') as f:

FileNotFoundError: [Errno 2] No such file or directory: 'data/nuscenes/nuscenes_map_infos_temporal_val.pkl'

During handling of the above exception, another exception occurred:

Traceback (most recent call last):

File "tools/maptrv2/nusc_vis_pred.py", line 391, in <module>

main()

File "tools/maptrv2/nusc_vis_pred.py", line 154, in main

dataset = build_dataset(cfg.data.test)

File "/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/datasets/builder.py", line 41, in build_dataset

dataset = build_from_cfg(cfg, DATASETS, default_args)

File "/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/utils/registry.py", line 55, in build_from_cfg

raise type(e)(f'{obj_cls.*\_name\_*}: {e}')

FileNotFoundError: CustomNuScenesOfflineLocalMapDataset: [Errno 2] No such file or directory: 'data/nuscenes/nuscenes_map_infos_temporal_val.pkl'

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work/third_party/MapTR$ python /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/make_mini_vis_cfg.py

mini config saved: /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep_mini_vis.py

test.ann_file = /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work/third_party/MapTR$ python /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/runpy_vis_with_inverse_patch.py \

tools/maptrv2/nusc_vis_pred.py \

projects/configs/maptrv2/maptrv2_nusc_r50_24ep_mini_vis.py \

/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \

--show-dir /home/wayne/maptr2_work/outputs/vis_pred_mini --score-thresh 0.3

[PATCH] torch.inverse -> CPU fallback enabled

/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/core/evaluation/kitti_utils/eval.py:9: NumbaDeprecationWarning: The 'nopython' keyword argument was not supplied to the 'numba.jit' decorator. The implicit default value for this argument is currently False, but it will be changed to True in Numba 0.59.0. See <https://numba.readthedocs.io/en/stable/reference/deprecation.html#deprecation-of-object-mode-fall-back-behaviour-when-using-jit> for details.

def get_thresholds(scores: np.ndarray, num_gt, num_sample_pts=41):

/home/wayne/maptr2_work/third_party/MapTR/mmdetection3d/mmdet3d/core/bbox/box_np_ops.py:786: NumbaDeprecationWarning: The 'nopython' keyword argument was not supplied to the 'numba.jit' decorator. The implicit default value for this argument is currently False, but it will be changed to True in Numba 0.59.0. See <https://numba.readthedocs.io/en/stable/reference/deprecation.html#deprecation-of-object-mode-fall-back-behaviour-when-using-jit> for details.

def points_in_convex_polygon_jit(points, polygon, clockwise=True):

projects.mmdet3d_plugin

2026-12-09 13:21:14,569 - mmdet3d - INFO - DONE create vis_pred dir: /home/wayne/maptr2_work/outputs/vis_pred_mini

WARNING!!!!, Only can be used for obtain inference speed!!!!

2026-12-09 13:21:14,586 - mmdet3d - INFO - Done build test data set

/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:341: UserWarning: The arguments \`feedforward_channels\` in BaseTransformerLayer has been deprecated, now you should set \`feedforward_channels\` and other FFN related arguments to a dict named \`ffn_cfgs\`.

warnings.warn(

/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:341: UserWarning: The arguments \`ffn_dropout\` in BaseTransformerLayer has been deprecated, now you should set \`ffn_drop\` and other FFN related arguments to a dict named \`ffn_cfgs\`.

warnings.warn(

/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:341: UserWarning: The arguments \`ffn_num_fcs\` in BaseTransformerLayer has been deprecated, now you should set \`num_fcs\` and other FFN related arguments to a dict named \`ffn_cfgs\`.

warnings.warn(

/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/mmcv/cnn/bricks/transformer.py:92: UserWarning: The arguments \`dropout\` in MultiheadAttention has been deprecated, now you can separately set \`attn_drop\`(float), proj_drop(float), and \`dropout_layer\`(dict)

warnings.warn('The arguments \`dropout\` in MultiheadAttention '

2026-12-09 13:21:14,776 - mmdet3d - INFO - loading check point

load checkpoint from local path: /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth

2026-12-09 13:21:15,055 - mmdet3d - INFO - DONE load check point

2026-12-09 13:21:20,067 - mmdet3d - INFO - BEGIN vis test dataset samples gt label & pred

[                                                  ] 0/242, elapsed: 0s, ETA:/home/wayne/miniconda3/envs/MapTRv2/lib/python3.8/site-packages/torch/\_tensor.py:575: UserWarning: floor_divide is deprecated, and will be removed in a future version of pytorch. It currently rounds toward 0 (like the 'trunc' function NOT 'floor'). This results in incorrect rounding for negative values.

To keep the current behavior, use torch.div(a, b, rounding_mode='trunc'), or for actual floor division, use torch.div(a, b, rounding_mode='floor'). (Triggered internally at  ../aten/src/ATen/native/BinaryOps.cpp:467.)

return torch.floor_divide(self, other)

[  ] 1/242, 0.9 task/s, elapsed: 1s, ETA:   274s/home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/core/bbox/coders/nms_free_coder.py:266: UserWarning: To copy construct from a tensor, it is recommended to use sourceTensor.clone().detach() or sourceTensor.clone().detach().requires_grad\_(True), rather than torch.tensor(sourceTensor).

self.post_center_range = torch.tensor(

[  ] 2/242, 1.0 task/s, elapsed: 2s, ETA[  ] 3/242, 1.1 task/s, elapsed: 3s, ETA[  ] 4/242, 1.1 task/s, elapsed: 4s, ETA[  ] 5/242, 1.1 task/s, elapsed: 4s, ETA[  ] 6/242, 1.1 task/s, elapsed: 5s, ETA[  ] 7/242, 1.1 task/s, elapsed: 6s, ETA[  ] 8/242, 1.2 task/s, elapsed: 7s, ETA[  ] 9/242, 1.2 task/s, elapsed: 8s, ETA[  ] 10/242, 1.2 task/s, elapsed: 9s, ET[  ] 11/242, 1.2 task/s, elapsed: 10s, E[  ] 12/242, 1.2 task/s, elapsed: 10s, E[  ] 13/242, 1.2 task/s, elapsed: 11s, E[  ] 14/242, 1.2 task/s, elapsed: 12s, E[  ] 15/242, 1.2 task/s, elapsed: 13s, E[  ] 16/242, 1.2 task/s, elapsed: 14s, E[  ] 17/242, 1.2 task/s, elapsed: 15s, E[  ] 18/242, 1.2 task/s, elapsed: 16s, E[  ] 19/242, 1.2 task/s, elapsed: 16s, ETA:   193stools/maptrv2/nusc_vis_pred.py:360: RuntimeWarning: More than 20 figures have been opened. Figures created through the pyplot interface (\`matplotlib.pyplot.figure\`) are retained until explicitly closed and may consume too much memory. (To control this warning, see the rcParam \`figure.max_open_warning\`).

plt.figure(figsize=(2, 4))

[  ] 20/242, 1.1 task/s, elapsed: 18s, ETA:   194stools/maptrv2/nusc_vis_pred.py:294: RuntimeWarning: More than 20 figures have been opened. Figures created through the pyplot interface (\`matplotlib.pyplot.figure\`) are retained until explicitly closed and may consume too much memory. (To control this warning, see the rcParam \`figure.max_open_warning\`).

plt.figure(figsize=(2, 4))

tools/maptrv2/nusc_vis_pred.py:346: RuntimeWarning: More than 20 figures have been opened. Figures created through the pyplot interface (\`matplotlib.pyplot.figure\`) are retained until explicitly closed and may consume too much memory. (To control this warning, see the rcParam \`figure.max_open_warning\`).

plt.figure(figsize=(2, 4))

[  ] 21/242, 1.1 task/s, elapsed: 18s, E

...

[> ] 239/242, 1.2 task/s, elapsed: 203s,[> ] 240/242, 1.2 task/s, elapsed: 203s,[> ] 241/242, 1.2 task/s, elapsed: 204s,[>>] 242/242, 1.2 task/s, elapsed: 205s, ETA:     0s2026-12-09 13:24:45,256 - mmdet3d - INFO -

DONE vis test dataset samples gt label & pred

(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work/third_party/MapTR$ python tools/maptr/generate_video.py /home/wayne/maptr2_work/outputs/vis_pred_mini --video-name demo_mini

[                                       [  ] 1/243, 4.2 task/s, elapsed: 0s, ETA[  ] 2/243, 4.9 task/s, elapsed: 0s, ETA

**这个 pkl 只是「val 集（6019 帧）的 info 文件」，不是模型依赖，也不是权重问题。** 它只影响「用官方 val 配置跑可视化/评估」这一条路，不影响其它验证。影响矩阵：

| 验证项                           | 是否受 val pkl 影响 | 说明                                          |
| ----------------------------- | -------------- | ------------------------------------------- |
| 7.0 mini 端到端推理（出检测结果）         | ❌ 不受           | 用自建 mini pkl（242 帧），已跑通                     |
| 7.1 官方可视化（用默认 config）         | ✅ 受影响          | 默认 config 的 `data.test.ann_file` 指向 val pkl |
| 7.1 官方可视化（用 mini config）      | ❌ 不受           | 见下方绕行方案，已实测出图                               |
| 7.2 视频 demo / 7.3 后处理单测       | ❌ 不受           | 纯脚本、numpy，不读 pkl                            |
| 后处理算法 / Orin 接口对接             | ❌ 不受           | 只消费检测张量（`scores_3d` 等）                      |
| 官方 mAP 评估（`dist_test_map.sh`） | ✅ 受影响          | 需 val pkl + map_ann_file（完整 trainval）       |
| 正式训练                          | ✅ 受影响          | 需 train pkl（已有 399 MB）+ trainval 图像         |

#### `map_ann_file`（AP 评估 GT 文件）的作用与影响（2026-12-09 厘清）

> 源码与配置中**没有** `ap_ann_file` 这个字段；对应的实际字段是 **`map_ann_file`**，  
> 默认配置值为 `data/nuscenes/nuscenes_map_anns_val.json`，即"给 chamfer / IoU / AP 类指标用的 GT 真值文件"。

**它只在官方评估链路被读写**（`tools/dist_test_map.sh` → `test.py --eval chamfer`），源码调用链：

- `_format_gt()`（`nuscenes_offlinemap_dataset.py:1401`）：文件不存在时，遍历数据集、用 `vectormap_pipeline` 生成 GT 并写入；
- `_format_bbox()`（`:1440`）：把预测结果转成 `nuscmap_results.json`，若 GT 文件缺失则先调 `_format_gt()`；
- `_evaluate_single()`（`:1516`）：`open(self.map_ann_file)` 读 GT，与预测结果一起算 chamfer / IoU。

**关键结论 1：这个文件不需要单独下载。** 只要 val pkl + map expansion geojson 齐全，第一次跑评估时代码会自己生成它。

**关键结论 2：换数据集必须删旧文件。** 代码逻辑是 `if not os.path.exists(map_ann_file): _format_gt() else: print('exist, not update')`，  
换了 val pkl 或数据集版本后若不删除旧的 `nuscenes_map_anns_val.json`，会**静默复用过期 GT**，导致评估指标错位。

**关键结论 3：不影响可视化。** `nusc_vis_pred.py` 只 `build_dataset(cfg.data.test)` + 设 `is_vis_on_test=True`，  
走 `vectormap_pipeline` 读 **info pkl 里的 `annotation` 字段**，全程不读 `map_ann_file`；所以 mini config 里删掉它是安全的。

| 验证项                         | 是否受 map_ann_file 影响 | 说明                                             |
| --------------------------- | ------------------- | ---------------------------------------------- |
| 7.0 mini 端到端推理（出检测结果）       | ❌ 不受                | 只做前向，不进入评估函数                                   |
| 7.1 官方可视化（默认 / mini config） | ❌ 不受                | 只读 info pkl 的 `annotation`，不读 GT json          |
| 7.2 视频 demo / 7.3 后处理单测     | ❌ 不受                | 纯脚本 + numpy                                    |
| 后处理算法 / Orin 接口对接           | ❌ 不受                | 只消费检测张量（`scores_3d` 等）                         |
| 官方 mAP / chamfer / IoU 评估   | ✅ **唯一受影响**         | 需 val pkl + map expansion geojson；GT json 自动生成 |
| 正式训练                        | ❌ 不受（训练用 GT 来自 pkl） | 需 train pkl + trainval 图像                      |

##### 绕行方案：用 mini pkl 让 7.1 出图（已实测成功）

关键依据（已核查源码）：

- `nusc_vis_pred.py` 第 155 行设 `dataset.is_vis_on_test = True`，会走 `vectormap_pipeline`；
- `vectormap_pipeline` 读的是 **info pkl 里预存的 `annotation` 字段**，不读 geojson 地图文件；
- mini pkl 的 242 帧**每帧都带 `annotation`**，因此可无缝替换 val pkl。

**【WSL】三步执行**（脚本已同步到 `~/maptr2_work/scripts/`）：

```bash
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR

# ① 生成 mini 版 config（把 test/val 的 ann_file 换成 mini pkl，去掉 map_ann_file）
python /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/make_mini_vis_cfg.py

# ② 用 wrapper 跑（注入 torch.inverse→CPU patch，规避 cuSOLVER 兼容问题）
python /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/runpy_vis_with_inverse_patch.py \
  tools/maptrv2/nusc_vis_pred.py \
  projects/configs/maptrv2/maptrv2_nusc_r50_24ep_mini_vis.py \
  /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --show-dir /home/wayne/maptr2_work/outputs/vis_pred_mini --score-thresh 0.3

# ③ 合成视频
python tools/maptr/generate_video.py /home/wayne/maptr2_work/outputs/vis_pred_mini --video-name demo_mini
```

> 第 ② 步的 wrapper 是必须的：官方脚本没打 `torch.inverse` CPU patch，直接跑到 transformer 几何计算会报  
> `RuntimeError: operation not supported when calling cusparseCreate(handle)`（torch 1.9.1 + RTX 4080 新驱动）。  
> 这与 7.0 节的 patch 是同一个问题，wrapper 只是把它做成不改动官方脚本的启动层。

**实测结果（2026-12-09）**：242 帧全部推理完成（约 211 秒，1.1 帧/秒），输出 2179 个文件到 `~/maptr2_work/outputs/vis_pred_mini/`，每个样本目录含：

- `PRED_MAP_plot.png`（预测 BEV：蓝色车道分隔线 / 红色道路边界 / 橙色人行横道 + 自车）✅ 已查看，结果合理
- `GT_fixednum_pts_MAP.png`（真值 BEV）
- `surroud_view.jpg`（6 相机环视拼图）+ 6 张单相机图

**结论**：val pkl 缺失**不阻塞任何当前验证**。要做官方 mAP 评估或正式训练时，才需要按第 5 节下载 v1.0-trainval + map expansion。

~~2026年12月9日-11点50分（用户实测：在 `tools/maptrv2` 目录 `ls` 确认脚本就在这里——这是本次路径差异的来源：脚本在此目录，但运行必须在仓库根）~~

~~(base) wayne@Wayne-Alienware:~/maptr2_work/third_party/MapTR/tools/maptrv2$ ls~~

~~av2_vis_pred.py~~

~~custom_av2_map_converter.py~~

~~custom_nusc_map_converter.py~~

~~nusc_vis_pred.py~~

~~(base) wayne@Wayne-Alienware:~/maptr2_work/third_party/MapTR/tools/maptrv2$~~

- 输出目录：`~/maptr2_work/outputs/vis_pred/`
- 合成视频（同样从仓库根执行）：
  ```bash
  cd ~/maptr2_work/third_party/MapTR
  python tools/maptr/generate_video.py ~/maptr2_work/outputs/vis_pred --video-name demo
  ```
  视频写在 visdir 的上一级：`~/maptr2_work/outputs/demo.mp4`（脚本 `video_path = osp.join(visdir/.., video_name + '.mp4')`）。

> 路径校验（实测）：从仓库根，`../../ckpts/` = `~/maptr2_work/ckpts/` ✓、`tools/maptr/generate_video.py` ✓、`projects/configs/...` ✓；  
> 从 `tools/maptrv2/`，`../../` = `MapTR/`（不是 `~/maptr2_work/`），这就是为什么必须用绝对路径。

### 7.2 视频 Demo（AR 投影：检测结果叠加到前视图）★ 2026-12-09 重写

> **本节已重写为真正出检测结果的版本**。旧脚本 `maptr2_demo_video.py` 只写帧信息、不推理（详见第 10 章 FAQ），  
> 已弃用。新脚本 `demo/maptr2_ar_demo.py` 做**真实推理 + 增强现实投影**：  
> 逐帧跑 MapTRv2 得到 BEV 矢量地图（`pts_3d`，自车坐标系），再用每帧标定的 `lidar2img[0]`  
> 把检测线段**反投影回 CAM_FRONT 前视图**，彩色叠加（蓝=分隔线 / 红=边界 / 橙=人行横道），  
> 输出带 AR 标注的 mp4。与 7.1 的 BEV 拼图不同，这是**前视画面 + 检测叠加**的直观效果。

**原理（含 2026-12-09 三处关键修正）**：

1. **坐标系修正（贴地）**：`pts_3d` 在 **ego 坐标系**（z=0 = 地面），而 `lidar2img` 期望 **LiDAR 坐标系**  
   （原点在车顶，比地面高 **1.863 m**）。若直接把 `(x,y,0,1)` 喂给 `lidar2img`，所有线段会被抬高 1.863 m  
   → **悬在半空**（第一版视频的 bug）。正确做法：
   ```
   ego2img = lidar2img @ inv(lidar2ego)      # lidar2ego 来自 img_metas
   像素 (u,v) = ego2img @ (x, y, 0, 1)
   ```
2. **轴序 + 符号修正（90° 旋转，2026-12-09 补充）**：MapTRv2 的 `pts_3d` 存的是 **(m0, m1)**，  
   其中 `m0` = 横向（pc_range 第 0/3 位，±15 m），`m1` = 纵向（第 1/4 位，±30 m，**+ = 前向**）。  
   而 ego 坐标系是 **(x=前, y=左, z=上)**，且 `m0` 正方向指向**右**（ego y 负方向）。
   - 错误做法：直接把 `(m0, m1, 0, 1)` 喂给 `ego2img` → 轴被对调，线段**横在路面**（旋转 90° 的 bug）。
   - 正确做法：先交换轴并取反横向符号：
     ```
     ego_x =  m1     # 前向 <- m1
     ego_y = -m0     # 左向 <- -m0（m0+ 指向右）
     像素 (u,v) = ego2img @ (ego_x, ego_y, 0, 1)
     ```
   - **判据来源（三重验证）**：① `point_cloud_range=[-15,-30,15,30]` 决定 m0=横向/m1=纵向；  
     ② 相机外参实测 `ego y=+3(左)→u=-105`、`ego y=-3(右)→u=940`，确认 y+=左；  
     ③ 用 pkl 的 GT 标注按同变换投影，蓝 divider 贴右侧车道线、绿 centerline 贴中间车道线。
3. **输入视频显式化**：新增 `--input-video`，指向与 pkl **同顺序、同帧数（242）** 的 CAM_FRONT 视频。  
   若文件不存在或帧数不符，脚本**自动从 pkl 的 242 张 CAM_FRONT 图像重新生成**（`inputs/cam_front_mini.mp4`），  
   保证视频帧与推理帧一一对应；`--no-autogen` 可禁用自动生成。
   > 注意：旧的 `inputs/sample.mp4` 是从 404 张 CAM_FRONT 拼的，与 mini pkl 的 242 帧**不对齐**，故不再使用。

按 `img_shape`(800×480) 与原始图像(1600×900) 比例缩放后画 polyline。相机标定来自 pkl 的 `img_metas`，  
所以**必须用 nuScenes mini 数据**（自带标定）；普通行车记录视频无标定，无法可靠反投影。

**【WSL】唯一执行命令**（从仓库根执行，无变量）：

```bash
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR

# 全量 242 帧（约 1 分钟；先跑 --max-frames 5 冒烟见下）
python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py \
  --config /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \
  --checkpoint /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl \
  --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 \
  --out /home/wayne/maptr2_work/outputs/demo_ar.mp4 \
  --score-thresh 0.3 --fps 10 --label
```

**冒烟测试（5 帧，约 1.4 秒，先验效果再跑全量）**：上面命令末尾加 `--max-frames 5`，  
把 `--out` 改成 `.../demo_ar_smoke.mp4` 即可。

**输出**：`~/maptr2_work/outputs/demo_ar.mp4`（1600×900，10 fps），每帧左上角显示

2026年12月9日-16点10分

  self.post_center_range = torch.tensor(

[AR demo] 40 frames, 9.2s elapsed

[AR demo] 80 frames, 18.0s elapsed

[AR demo] 120 frames, 26.9s elapsed

[AR demo] 160 frames, 36.4s elapsed

[AR demo] 200 frames, 45.5s elapsed

[AR demo] 240 frames, 55.1s elapsed

[AR demo] DONE: 242 frames, avg 6.9 projected dets/frame, 55.6s -> /home/wayne/maptr2_work/outputs/demo_ar_2.mp4

|              |         |                                              |
| ------------ | ------- | -------------------------------------------- |
| \`MapTRv2 AR | frame N | dets M/K\`（M=成功投影数 / K=超阈值检测数），线段带类别名+置信度标签。 |

> 脚本内置 `torch.inverse` → CPU patch（与 7.0/7.1 同一 cuSOLVER 兼容问题），无需外部 wrapper。  
> `--cam 0` = CAM_FRONT（默认）；`--cam 1/2` 可切到前右/前左相机。  
> **实测（2026-12-09 三处修正全部完成后）**：5 帧冒烟平均 8.4 投影检测/帧；全量 242 帧 **60.3 秒**，  
> 平均 **6.9 投影检测/帧**，输出 `demo_ar.mp4` 42 MB。抽帧确认：直行帧 blue `divider` 贴合中央车道线、  
> red `boundary` 落在路缘；路口帧橙黄 `ped_crossing 0.98` 精确贴合斑马线。**线段沿路面纵向延伸，  
> 不再横在路面、不再悬空**。
>
> **踩坑记录（迭代顺序，供复现参考）**：  
> ① 第一版直接把 `(m0,m1,0,1)` 喂 `lidar2img` → 线段悬空（差 1.863 m）；  
> ② 加 `ego2img=lidar2img@inv(lidar2ego)` 后贴地，但线段**横在路面（旋转 90°）**，且投影数掉到 2.1/帧；  
> ③ 确认 MapTR 存的是 `(m0=横向, m1=纵向)`、m0+ 指向右，改为 `ego=(m1, -m0)` 后完全正确，投影数回到 6.9/帧。  
> **诊断方法**：写 2×2 对比图试 4 种轴映射（当前/交换/交换+翻转x/交换+翻转y），再用 pkl 的 GT 标注按同变换投影交叉验证。
>
> **为什么有些帧 `dets M/K` 里 M<K（有检测没全画）？** 物理正确、非 bug：部分检测在自车后方/侧后方（`z<0`），  
> CAM_FRONT 前视相机看不到，强行显示会把后方线段翻转到天空/建筑上（已用 nofilter 图验证）。  
> 脚本 `z>0` 过滤只保留前方可见元素。若要看到后方检测，用 `--cam` 切其它相机，或用 7.1 的 BEV 全景。

### 7.3 后处理算法单元测试（不依赖 ML 环境）

> **路径修正**：脚本实际在 `~/maptr2_work/tests/`（内有 `maptr2_unit_test.py` 与 `maptr2_postprocess.py`）。  
> 该测试只依赖 numpy，用 base 环境的 python 即可，无需激活 MapTRv2。

**【WSL】**

```bash
cd ~/maptr2_work/tests
/home/wayne/miniconda3/bin/python maptr2_unit_test.py
```

> 已验证（2026-12-09 复核）：`5 passed, 0 failed, 5 total` —— 共线折线简化 4 点→2 点、
> ego→world `[1,0]+pose[10,20,0]→[11,20]`、阈值过滤保留 1/2、Chamfer 自距离为 0、时序 track_id 稳定。
>
> **2026-12-09 修正**：该脚本原为 pytest 风格函数定义，直接 `python xxx.py` 只定义不执行，退出码 0 是
> **假通过**（且环境未装 pytest）。已补 `if __name__ == "__main__"` 独立 runner，现在直接运行会真正打印
> 逐项 PASS/FAIL 并在失败时返回非 0。亦可用 `python -m pytest -q maptr2_unit_test.py`（需另装 pytest）。

**【Win-GitBash】远程一键验证**（本机无 numpy 时，直接从 Windows 侧调用 WSL）：

```bash
MSYS2_ARG_CONV_EXCL='*' MSYS_NO_PATHCONV=1 wsl.exe -d UniAD -- \
  bash /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/wsl_run_tests.sh
```

---

## 8. 感知后处理架构（Orin 集成用）★ 2026-12-09 重写

> **结论先行：后端处理应以 C++ 为主开发，Python 仅保留算法验证原型。** 原因：Orin 端要求确定性低延迟、无 GIL、无 Python 运行时依赖，且要直接吃 TensorRT 输出内存；而 ID 分配 / 跟踪 / 卡尔曼滤波这类逐帧状态机是典型的低延迟 C++ 场景（Eigen3 即可，无需上 GPU）。

### 8.1 先分清两条数据链（关键，别混为一谈）

| 链路 | 数据 | 模型 | 后处理重点 |
| --- | --- | --- | --- |
| **静态地图元素** | 折线 `pts_3d (N,20,2)` + score + label | MapTRv2 | 阈值 / Chamfer 去重 / RDP 简化 / ego→world / EMA 平滑 |
| **动态目标** | 框中心 `(x,y,z)` + 类别 + score | 另一检测链路（BEVFormer / YOLO / 自定义） | **ID 分配 / 跟踪 / 卡尔曼滤波 / 位置·速度·加速度 + 均值方差** |

你关心的"目标 ID 分配、跟踪、卡尔曼滤波、位置&速度&加速度及均值方差"属于**动态目标链**。MapTRv2 本身不输出动态目标框——它是静态地图模型。两条链共用同一套 C++ 解析层和后端框架，但输入张量不同。

```
TensorRT 输出张量
   └─ 数据解析层 (C++)：阈值 → 轴变换 → ego→world → 结构化 Detection
        ├─ 静态地图后处理：去重 / RDP / EMA → MapElements.msg
        └─ 动态目标后处理：预测 → 门控 → 匈牙利 ID 分配 → KF 更新 → TrackedObjects.msg
```

### 8.2 模型数据解析（明确"解析什么、怎么解析"）

C++ 后端第一步是把模型裸张量变成结构化对象（`parser.hpp`）：

1. **阈值过滤**：`score >= 0.3`。
2. **轴变换（静态地图专用，踩过坑）**：MapTRv2 的 `pts_3d` 存 `(m0, m1)`，`m0`=横向(±15m, 正指右)、`m1`=纵向(±30m, 正指前)；ego 系是 `(x=前, y=左)`。所以 `ego=(m1, -m0)`——和 7.2 AR demo 修 90° 旋转是同一个结论。
3. **ego→world**：`[wx,wy] = R(yaw)·[ego_x,ego_y] + [pose.x,pose.y]`。
4. **填充** `Detection{label, score, pts_world / center, timestamp}`。

### 8.3 动态目标跟踪核心（ID / KF / 均值方差）

**状态设计**：常加速度（CA）模型，6 维状态 `x=[px,py,vx,vy,ax,ay]ᵀ`，协方差 `P` 为 6×6。

- 均值 `μ` = 状态向量本身（位置、速度、加速度的最佳估计）；
- 方差 = `P` 的对角线，`sqrt(P(i,i))` 就是对应状态的**标准差**（不确定度）；
- 观测 `z=[px,py]`，观测矩阵 `H` 为 2×6（只取位置）。

**每帧流程**（`tracker.hpp`）：

1. **预测**：`μ⁻=Fμ`，`P⁻=FPFᵀ+Q`（F 为匀加速转移矩阵，Q 为过程噪声）。
2. **门控**：计算新检测与每个 track 的马氏距离平方 `d²=(z-Hμ⁻)ᵀS⁻¹(z-Hμ⁻)`，超卡方阈值（95%→5.99，99%→9.21）的配对直接排除。
3. **ID 分配**：用**匈牙利算法**在代价矩阵（马氏距离）上求全局最优一对一匹配——比贪心最近邻更稳，避免 ID 跳变/交换。
4. **更新**：Kalman 增益 `K=P⁻HᵀS⁻¹`，Joseph 形式更新 P 保证对称正定。
5. **生命周期**：连续命中 `≥3` 帧转 Confirmed（分配正式 ID 并持续维护）；连续丢失 `>10` 帧删除；丢帧期间用预测值 coast，**复现时复用同一 ID**。

### 8.4 可运行 C++ 参考实现（已在本机编译+验证）

路径：`~/maptr2_work/cpp_postprocess/`（Windows 源 `cpp_postprocess/`），header-only，Eigen3 + C++17：

```
cpp_postprocess/
├── include/
│   ├── types.hpp          # 数据结构：Detection / Belief / Track / TrackedObject
│   ├── parser.hpp         # 数据解析：BEV(或框) → world
│   ├── map_post.hpp       # 静态地图：Chamfer 去重 + RDP 简化
│   ├── kalman.hpp         # CA 卡尔曼：predict / update(Joseph) / mahalanobis2
│   ├── association.hpp    # 匈牙利算法 O(n³) + 卡方门控
│   └── tracker.hpp        # 跟踪器：预测→门控→分配→更新→生命周期
├── src/main.cpp           # 4 个演示
└── CMakeLists.txt
```

编译运行（WSL，约 5 秒）：

```bash
cd ~/maptr2_work/cpp_postprocess
cmake -S . -B build && cmake --build build
./build/maptr2_pp
```

**实测输出（2026-12-09，g++ 11.4 + Eigen3）**：

| 演示 | 结果 |
| --- | --- |
| 数据解析 | BEV 前视 5m/10m、yaw=90° → world `(10,25)/(10,30)` ✅ |
| RDP 简化 | 共线 4 点 → 2 点 ✅ |
| 卡尔曼 (a=0.5m/s²) | t=1.2s 估计 `acc=0.56`（收敛真值），`std_pos=(0.26,0.26)` 同期下降 ✅ |
| ID 保持 | 丢 1 帧后目标重现，track 数=1、ID 复用 ✅ |

### 8.5 Orin 落地建议

- **部署形态**：Python 侧只做模型导出（TRT engine）；C++ 后端作为独立 ROS2 节点，直接读 engine 输出 buffer，零 Python 依赖。
- **状态估计输出**：每帧发布 `TrackedObject`，含 `position/velocity/acceleration` 及其 `std_*`（协方差对角线），下游用马氏距离做异常检测、用协方差做融合权重。
- **性能**：Eigen 固定维度矩阵 + 环形缓冲 track 表，单帧跟踪开销在微秒级，瓶颈只在推理。
- **静态地图分支**：MapTRv2 输出接 `map_post.hpp`，输出 `MapElements.msg` / lanelet2；若地图真值长期稳定，可对地图元素单独做 EMA 而非 KF（地图静止，无需速度状态）。
- **扩展**：多目标时匈牙利算法复杂度 O(n³)，n 通常 <100，Orin 完全够；如需 CT-RV（转弯）模型，把 `kalman.hpp` 的 F/Q 换成匀速转弯即可。

---

## 9. 数据采集、标注、训练、对比验证流程（规划）

| 阶段 | 关键动作                             | 命令/工具                                               |
| -- | -------------------------------- | --------------------------------------------------- |
| 采集 | 6 相机同步 + CAN/ego_pose 录制         | ROS2 rosbag + nuScenes 格式转换                         |
| 标注 | 矢量化折线（divider/ped/boundary）      | CVAT / Label Studio → nuScenes map geojson          |
| 转换 | 生成 info pkl                      | `tools/create_data.py nuscenes --version v1.0-mini` |
| 训练 | 单卡/多卡                            | `bash tools/dist_train.sh <config> 1`（先 mini 冒烟）    |
| 评估 | mAP / AP_div / AP_ped / AP_bound | `bash tools/dist_test_map.sh <config> <ckpt> 1`     |
| 对比 | MapTRv2 vs BEVFormer 后处理         | 同一 val 集，比较 mAP 与车道线连续性                             |

---

## 10. 常见问题速查

| 现象                                                                              | 原因                                                                    | 解决                                                                           |
| ------------------------------------------------------------------------------- | --------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `ModuleNotFoundError: numba` / `numba.errors`                                   | mmdet3d 评估依赖；numba 0.57 移除了 `numba.errors`                            | 装 `numba==0.57.1`；在 numba 包目录建 `errors.py`：`from numba.core.errors import *` |
| `ModuleNotFoundError: lyft_dataset_sdk` / `IPython` / `av2` / `nuscenes-devkit` | plugin 无条件导入这些模块                                                      | 逐个 `pip install`；**av2 必须固定 0.2.1**（0.3.1 需 Python≥3.9）                      |
| `KeyError: 'MapTRv2 is not in the models registry'`                             | 未导入 plugin                                                            | 按 `cfg.plugin` 逻辑 `importlib.import_module('projects.mmdet3d_plugin')`       |
| `conda: command not found`                                                      | conda 未加入 PATH                                                        | `source /home/wayne/miniconda3/etc/profile.d/conda.sh`                       |
| git clone TLS -110                                                              | WSL 直连 GitHub 不稳                                                      | codeload 压缩包下载                                                               |
| `mmcv._ext not found`                                                           | mmcv-full 版本/编译不匹配                                                    | 用 cu111/torch1.9 索引安装 1.4.0                                                  |
| `nvcc not found`                                                                | 无 CUDA Toolkit                                                        | `sudo apt install nvidia-cuda-toolkit`                                       |
| Google Drive 权重下不动                                                              | 网络不可达                                                                 | Win 端代理下载后 `cp /mnt/c/...`                                                   |
| 7.2 `demo_result.mp4` 只有帧信息、无检测标注                                               | 脚本 `maptr2_demo_video.py` 主循环未调用推理与绘图，仅 putText 帧号（设计如此，非错误）          | 要带标注的视频请用 7.1 的 `demo_mini.mp4`（6 相机 + PRED BEV），详见 7.2 开头说明                 |
| 视频 demo 想对自定义视频出检测                                                              | 单目视频属分布外输入，无法给可信检测                                                    | 用 nuScenes 6 相机 mini pipeline（7.0/7.1）出结果，再接入绘图                              |
| pkl 与 mini 数据不匹配                                                                | 官方 pkl 基于 trainval                                                    | 用 mini 重新生成 info                                                             |
| `can't open file '/home/wayne/build_mini_infos.py'`                             | 脚本不在 `~`，实际在 `~/maptr2_work/scripts/`                                 | 命令补全为 `python ~/maptr2_work/scripts/build_mini_infos.py`                     |
| `sample cam paths exist: 0 miss: 30`（误报）                                        | pkl 路径含 `./data/nuscenes/` 前缀，被重复拼接                                   | 已修脚本：剥离前缀后为 `60 miss: 0`                                                     |
| `here-document ... wanted 'PY'` 警告                                              | 两个 `<<'PY'` 只有一个结束符                                                   | 已修 `link_mini_data.sh`：单 here-doc + 显式解释器                                    |
| `det_groups=0` 但实际有检测结果                                                         | 统计只认 list/tuple，`pts_bbox` 是 dict                                     | 已修：直接读 `scores_3d`，输出 `dets=50`                                              |
| `No module named 'numpy._core'` 加载 pkl                                          | pkl 由 numpy 2.x（base）生成，推理环境是 numpy 1.24                              | 必须用 MapTRv2 环境的 python 重新生成 pkl                                              |
| 想搞清 pkl 里到底有什么 / 自制 pkl                                                      | pkl = 数据集索引+GT 预处理的 pickle（dict{infos,metadata}）                      | 见 5.2.1 深度解析；自制用 `create_data.py` 或从 trainval pkl 按 token 过滤                   |
| Orin 后处理要不要 C++ / ID 分配怎么做                                                   | 后端需确定性低延迟、无 GIL、直接吃 TRT 输出                                            | 见第 8 章：C++ 为主，匈牙利 ID 分配 + CA 卡尔曼；参考实现 `~/maptr2_work/cpp_postprocess/` 已编译验证 |
| 7.1 相对路径全落空 / `No module named 'projects'`                                      | 在 `tools/maptrv2/` 执行了仓库根的命令；`../../` 指向 `MapTR/` 而非 `~/maptr2_work/` | 先 `cd ~/maptr2_work/third_party/MapTR`；config/ckpt/show-dir 一律用绝对路径（见 7.1）   |
| `FormatCode() got an unexpected keyword argument 'verify'`（cfg.dump 处）          | yapf ≥ 0.40 移除了 `verify`，mmcv 1.4.0 依赖旧签名                             | `pip install yapf==0.30.0`                                                   |
| 7.1 报 `nuscenes_map_infos_temporal_val.pkl` 不存在                                 | 缺 trainval 数据（非路径问题）                                                  | 按第 5 节下载 v1.0-trainval；mini 请用 7.0 节流程                                       |

---

## 11. 本次实测验证结果（2026-12-06）

### 已完成并验证通过

| 项目                | 实测输出                                                                                                                        |                   |                           |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------- | ----------------- | ------------------------- |
| 独立环境              | `MapTRv2` Python 3.8.20（原 `MapTR` 环境未改动）                                                                                    |                   |                           |
| 核心依赖              | `torch 1.9.1+cu111`、`mmcv 1.4.0`、`mmdet 2.14.0`、`mmseg 0.14.1`、`mmdet3d 0.17.2`、`timm 0.9.5`、`numpy 1.24.4` 全部导入 OK         |                   |                           |
| CUDA              | `cuda True`；GPU RTX 4080 Laptop 12.9 GB；CUDA 矩阵运算测试通过                                                                       |                   |                           |
| CUDA 算子           | `GeometricKernelAttention`（GKT）编译安装成功                                                                                       |                   |                           |
| Plugin            | `import projects.mmdet3d_plugin` 成功                                                                                         |                   |                           |
| **模型构建**          | \*\*\`[OK] model built: MapTRv2                                                                                             | parameters: 40.6M | GPU memory: 0.16 GB\`\*\* |
| 配置解析              | `model type: MapTRv2`；`dataset: CustomNuScenesOfflineLocalMapDataset`                                                       |                   |                           |
| 标注 pkl            | train 399 MB（28130 帧）、val 85 MB，均可 `pickle.load`                                                                            |                   |                           |
| Backbone          | `resnet50-19c8e357.pth` 98 MB 已下载                                                                                           |                   |                           |
| **MapTRv2 预训练权重** | **`maptrv2_nusc_r50_24ep.pth` 463 MB（484,938,157 B），大小精确匹配，`torch.load` 正常（734 张量），`load_checkpoint` 进模型无 shape 警告，GPU 就绪** |                   |                           |
| 后处理单元测试           | 共线折线 4→2 点、ego→world `[1,0]+pose(10,20,0)→[11,20]`、阈值过滤 2→1，均通过                                                             |                   |                           |
| **mini 端到端推理**    | mini 242 帧 + 真实权重跑通：dets=50/帧，score 0.009~0.976，divider 27 / ped 1 / boundary 22                                            |                   |                           |

### 数据体积与增量下载决策（2026-12-06 实测/核实）

| 数据包                             | 体积                                                                       | 是否必需                              | 说明                                   |
| ------------------------------- | ------------------------------------------------------------------------ | --------------------------------- | ------------------------------------ |
| nuScenes **mini**（已有）           | 9.5 GB（samples 706M / sweeps 4.4G / can_bus 4.4G / maps 5.6M / meta 32M） | ✅ 已具备                             | 10 场景 / 404 关键帧；**已能跑通推理**（见 7.0）    |
| Map expansion **v1.3**（geojson） | ~1.9 GB（11 张地图）                                                          | ⚠️ 推理/可视化**非必需**；仅训练真值生成或官方评估脚本必需 | 当前 mini 只有 4 张 PNG（5.6 MB），无 geojson |
| nuScenes **v1.0-trainval** 全量   | ~300 GB（10 个 blobs 分包）                                                   | ⚠️ **训练必需**；demo/后处理验证非必需         | 1000 场景 / 28130 帧；当前 pkl 按此版本生成      |
| nuScenes v1.0-test              | ~50 GB                                                                   | ❌ 仅榜单测试需要                         | —                                    |

**结论：做 demo 与后处理验证，以上数据包都不用下载。** 7.0 节已用 mini + 真实权重跑出检测结果。  
只有进入**阶段 4 正式训练**时，才需要 trainval（~300 GB）+ map expansion v1.3（~1.9 GB）生成完整地图真值。

> 增量下载顺序建议：① 先下 map expansion v1.3（~1.9 GB，可用官方可视化脚本 + 完整 GT 评估）  
> ② 确认要训练后再下 trainval（~300 GB，10 个 blobs 可分批）。

### 未完成（阻塞，需用户介入）

| 项目                 | 阻塞原因                                                                                                                       | 解决动作                                                 |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| 官方可视化脚本 / 完整 GT 评估 | 可视化**已绕行解决**（见 7.1 mini）；完整 GT 评估需 val pkl + map expansion geojson（`map_ann_file` 会自动生成）                                   | 仅当要跑 chamfer/IoU 指标时增量下载 map expansion v1.3（~1.9 GB） |
| 正式训练 MapTRv2       | 需完整 trainval（~300 GB）                                                                                                      | 进入阶段 4 时再下载，10 个 blobs 分批                            |
| 视频 demo 实际检测输出     | 2026-12-09 实测：`demo_result.mp4`（7.2 脚本）**只有左上角帧信息、无标注**，因主循环从未调用推理/绘图；带检测的视频是 7.1 的 `demo_mini.mp4`（6 相机 + PRED BEV，已抽帧确认） | 要看标注直接用 `demo_mini.mp4`；自定义视频出检测需把 7.0/7.1 结果接入绘图    |

> 权重已就位（Win 端 `drive.usercontent.google.com` + `confirm=t` 直链下载，见第 6 节方案 A）。  
> **mini 数据已能实时输出矢量地图检测结果**（见 7.0）；剩余数据包均为"训练/完整评估"阶段增量需求，不阻塞当前验证。

---

|               |                 |                                |
| ------------- | --------------- | ------------------------------ |
| **文档版本**：v1.1 | 生成日期：2026-12-06 | 环境：WSL UniAD + RTX 4080 Laptop |
