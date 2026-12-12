# MapTRv2 数据集制作 → 推理 → AR 可视化 完整命令流程

> 适用目标：在 **WSL 本地开发环境** 用 nuScenes mini 数据跑 MapTRv2，输出"前视图 + BEV 检测投影"的 AR 视频。
> 全部命令使用**绝对路径**，可直接复制执行。所有路径以 `wayne` 用户、`/home/wayne/maptr2_work` 为工作根目录。
> 本文与 `MapTRv2_操作手册.md`（部署细节）、`MapTRv2_部署操作手册.md`（Orin 部署）配套。

---

## 0. 运行环境前置（必须先确认）

| 项 | 值 | 说明 |
|---|---|---|
| WSL 发行版 | `UniAD`（默认发行版） | `wsl -d UniAD`；不要用已停机的 `Ubuntu` |
| conda 环境 | `MapTRv2` | Python 3.8 + torch 1.9.1+cu111 + mmcv-full 1.4.0 |
| 数据集根 | `/home/wayne/bev_mapper/datasets/nuScenes/v1.0-mini` | 真实 mini 数据（10 scenes / 404 samples） |
| 工作根 | `/home/wayne/maptr2_work` | 符号链接 `data/nuscenes → 真实 mini` |
| 权重 | `/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth` | 463 MB，官方 R50 24ep |
| GPU | RTX 4080 (sm_89) | 本机推理用；`torch.inverse` 已 patch 到 CPU 规避 cuSOLVER 兼容问题 |

**环境自检（一条命令）**：

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python -c 'import torch,mmcv; print(\"torch\",torch.__version__,\"cuda\",torch.cuda.is_available(),\"mmcv\",mmcv.__version__)' && ls -lh /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth"
```

预期输出：`torch 1.9.1+cu111 cuda True mmcv 1.4.0` + 权重 463 MB。

---

## 1. 核心概念：info pkl 是什么，为什么是 242 帧

### 1.1 info pkl 的本质

`nuscenes_map_infos_temporal_*.pkl` 是 MapTRv2 数据集的**索引 + 预计算地图真值**文件，不是模型权重也不是原始数据。结构：

```
dict
├── infos: list[N]          # 每帧一个 dict（token/位姿/6相机标定/地图GT）
└── metadata: {'version': ...}
```

每个 `infos[i]` 关键字段：
- `token` / `scene_token` / `prev` / `next`：样本拓扑
- `ego2global_translation` / `ego2global_rotation`：自车位姿
- `cams`：`CAM_FRONT/FRONT_RIGHT/FRONT_LEFT/...` 6 个相机，每个含 `data_path`、`cam_intrinsic`、`sensor2lidar`、`sensor2ego`
- **`annotation`**：矢量地图 GT（`divider`/`ped_crossing`/`boundary`/`centerline`，每类是 `list[(K,2)]` 折线）——**这是能免下载 map expansion 就能可视化的原因**
- `sweeps`：历史帧列表

### 1.2 为什么默认只有 242 帧（不是 404）

**这是理解全流程的关键**。实测数字：

| 来源 | mini 命中帧数 | 涉及 scene |
|---|---|---|
| train split pkl（28130 帧） | **242** | scene-0061/0655/0757/1077/1094/1100（6 个） |
| val split pkl（6019 帧） | **162** | scene-0103/0553/0796/0916（4 个） |
| **合计** | **404** | 全部 10 个 mini scene，**零重叠** |

**原因**：mini 数据有 404 个 keyframe sample，但官方 pkl 按 `v1.0-trainval` 的划分把 mini 的 10 个 scene 拆到了 train/val 两个 split。原来的 `build_mini_infos.py` **只过滤了 train pkl**，所以只拿到 242 帧；另外 162 帧在 val pkl 里（这也是手册里 `nuscenes_map_infos_temporal_val.pkl` 缺失会影响官方评估但不影响 demo 的原因）。

**关键结论**：想要 404 帧全集，必须**合并 train + val pkl**。想要任意子集，按 scene/帧号筛选即可。

### 1.3 为什么 pkl 里必须有 annotation

这些 `annotation` 是官方用 map expansion v1.3 geojson 预计算好的地图矢量真值。只有存在于完整 train/val pkl 里的帧才有它。因此：
- 自定义筛选必须**从这两个 pkl 过滤**，不能凭空造 frame（否则没有 GT、可视化脚本读不到 annotation）
- 环境变量必须用 MapTRv2 的 python（numpy 1.24），用 base（numpy 2.x）加载会报 `numpy._core` 错误

---

## 2. 制作数据集：info pkl 的四种生成方式

配套脚本：`/home/wayne/maptr2_work/scripts/build_custom_infos.py`（Windows 源文件 `C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/build_custom_infos.py`）。

### 2.0 前置：数据软链接（首次部署执行一次）

```bash
wsl -d UniAD bash -lc "mkdir -p /home/wayne/maptr2_work/data && ln -sfn /home/wayne/bev_mapper/datasets/nuScenes /home/wayne/maptr2_work/data/nuscenes && ls -lh /home/wayne/maptr2_work/data/nuscenes/samples/CAM_FRONT | head -3"
```

### 2.1 方式 A：全部 404 帧（train + val 合并）

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_custom_infos.py --preset all404"
```

输出：`/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_custom.pkl`（404 帧，4.4 MB）。

### 2.2 方式 B：只选指定 scene

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_custom_infos.py --scenes scene-0061,scene-0655 --tag twoscenes"
```

输出：`nuscenes_map_infos_twoscenes.pkl`（80 帧），日志打印每个 scene 的帧数。

### 2.3 方式 C：按帧间隔 / 每 scene 上限

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_custom_infos.py --scenes scene-0061 --max-per-scene 40 --step 3 --tag s61_step3"
```

输出：`nuscenes_map_infos_s61_step3.pkl`（scene-0061 的 39 帧每 3 取 1 → 13 帧）。参数：`--step N` 每 N 帧取 1；`--max-per-scene M` 每 scene 最多 M 帧。

### 2.4 方式 D：均匀抽样 N 帧

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_custom_infos.py --nframes 60 --tag sample60"
```

输出：`nuscenes_map_infos_sample60.pkl`（从 404 帧均匀抽 60 帧，每个 scene 约 6 帧）。

### 2.5 验证生成的 pkl

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python - <<'PY'
import pickle, collections
p='/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_sample60.pkl'
d=pickle.load(open(p,'rb')); infos=d['infos']
print('frames:',len(infos))
print('cams per frame:',len(infos[0]['cams']))
print('annotation keys:',sorted(infos[0]['annotation'].keys()))
print('first token:',infos[0]['token'])
PY"
```

预期：`frames: 60`、`cams per frame: 6`、`annotation keys: ['boundary','centerline','divider','ped_crossing']`。

### 2.6 前视单相机 pkl（只保留 CAM_FRONT）

为"只用前视摄像头"准备。AR demo 脚本的 `--front-only` 会**自动生成**这个 pkl，也可手动生成：

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/build_front_only_pkl.py"
```

输出：`nuscenes_map_infos_temporal_mini_front.pkl`（242 帧，每帧 `cams` 只有 `CAM_FRONT`，1.9 MB）。原理：dataset 用 `for cam_type, cam_info in info['cams'].items()` 动态加载相机，pkl 里放几个就加载几个。

---

## 3. 只用前视摄像头的完整说明

### 3.1 能做到什么

**能**：只用 `CAM_FRONT` 一张图做 MapTRv2 推理，把 BEV 地图元素投影到这张前视图上，输出 AR 视频。已实测通过（5 帧冒烟，5.4 投影检测/帧，0.5 秒）。

### 3.2 技术障碍与解决

MapTRv2 官方代码 `maptrv2.py:85-86` 有：

```python
if img.dim() == 5 and img.size(0) == 1:
    img.squeeze_()     # 假设 batch=1 时一定有多相机
```

单相机时 `[1,1,3,H,W]` 被 squeeze 成 `[3,H,W]`，ResNet 报 `Expected 4-dimensional input`。

**解决**：AR demo 脚本内置 `patch_single_camera()`，在模型构建前把 `extract_img_feat` 替换为 reshape 版本（保留相机维度）。命令加 `--front-only` 即可，无需改仓库源码。

### 3.3 代价（必须知道）

权重是 **6 相机环视训练**的，只用单目是分布外输入：
- 检测数变少：6 相机约 7~8 投影/帧 → 单相机约 4~5/帧
- 置信度降低：实测 `divider 0.42`（6 相机同场景 0.95）、`boundary 0.34`
- 视野受限：只能看前方，后方/侧后方检测物理上不可见（前视相机看不到）

**结论**：单前视适合"只有一路前视相机的演示/工程约束"场景；追求检测质量仍推荐 6 相机推理 + 前视投影（默认模式）。

### 3.4 单相机 AR 命令

```bash
wsl -d UniAD bash -lc "cd /home/wayne/maptr2_work/third_party/MapTR && PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR /home/wayne/miniconda3/envs/MapTRv2/bin/python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 --out /home/wayne/maptr2_work/outputs/demo_ar_front.mp4 --front-only --score-thresh 0.3 --fps 10 --label"
```

脚本自动：① 从源 pkl 生成 `_front.pkl`；② patch 模型 squeeze bug；③ 跑推理 + AR 投影。

---

## 4. 推理与 AR 可视化：完整链路

### 4.1 标准流程（6 相机推理 → 前视投影）

**前置**：确认工作目录与 PYTHONPATH（所有命令从 MapTR 仓库根执行）：

```bash
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
```

**步骤 1：推理 + AR 出图（一步到位）**：

```bash
python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py \
  --config /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \
  --checkpoint /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl \
  --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 \
  --out /home/wayne/maptr2_work/outputs/demo_ar.mp4 \
  --score-thresh 0.3 --fps 10 --label
```

关键点：
- `--input-video` 必须与 pkl **同顺序、同帧数**（默认 mini 242 帧）。脚本启动检查帧数，不符则自动从 pkl 图像路径重新生成（保证视频帧 ↔ 推理帧对齐）。
- 输出：`/home/wayne/maptr2_work/outputs/demo_ar.mp4`（1600×900 @10fps，42 MB）。

**步骤 2：用自定义 pkl 换一批帧**（把 `--info-pkl` 换成第 2 章产物，`--input-video` 换独立文件名）：

```bash
python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py \
  --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_sample60.pkl \
  --input-video /home/wayne/maptr2_work/inputs/cam_front_sample60.mp4 \
  --out /home/wayne/maptr2_work/outputs/demo_ar_sample60.mp4 \
  --score-thresh 0.3 --fps 10 --label
```

脚本自动生成 60 帧对齐视频并推理（实测 7.4 投影/帧）。

**步骤 3：冒烟测试（先验效果再全量）**：任意命令末尾加 `--max-frames 5`，`--out` 换成 `..._smoke.mp4`。

### 4.2 投影原理三处关键修正（已内置脚本）

1. **高度**：`pts_3d` 在 ego 系 z=0（地面），`lidar2img` 期望 LiDAR 系（原点高 1.863 m）。直接投影会悬空 → 用 `ego2img = lidar2img @ inv(lidar2ego)`。
2. **轴序**：`pts_3d = (m0 lateral, m1 longitudinal)`，ego = (x fwd, y left)。`m0+` 指向右 → `ego_x = m1, ego_y = -m0`。直接喂 `(m0,m1)` 会横在路面（90° 旋转）。
3. **缩放**：投影坐标基于 `img_shape`（800×480），画到 1600×900 原图需乘 `sx=W/iw, sy=H/ih`。

### 4.3 输出内容解析

每帧左上角：`MapTRv2 AR | frame N | dets M/K`（M=成功投影数，K=超阈值检测数）。彩色线条：
- 蓝色 `divider` 车道分隔线
- 橙黄 `ped_crossing` 人行横道
- 红色 `boundary` 道路边界
- 青色 `centerline` 中心线

**排查**：某路口帧 `dets 0/15` 是物理正确——15 个检测中 14 个在自车后方（投影 z<0），前视相机看不到。

### 4.4 验证 AR 视频（抽帧）

```bash
wsl -d UniAD bash -lc "ffmpeg -y -loglevel error -ss 6 -i /home/wayne/maptr2_work/outputs/demo_ar.mp4 -frames:v 1 /home/wayne/maptr2_work/outputs/ar_check.jpg && cp /home/wayne/maptr2_work/outputs/ar_check.jpg /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/ar_check.jpg"
```

然后在 Windows 打开 `C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/ar_check.jpg` 目视确认线条贴合车道线/路缘。

---

## 5. 常见问题

| 现象 | 原因 | 解决 |
|---|---|---|
| `numpy._core` 加载 pkl 报错 | base 环境 numpy 2.x 生成/加载 | 始终用 `conda activate MapTRv2`（numpy 1.24） |
| 只有 242 帧，缺 4 个 scene | 只过滤了 train pkl | `--preset all404` 合并 train+val |
| 单相机报 `Expected 4-dimensional input` | 官方 squeeze 假设 | 加 `--front-only` |
| AR 线条悬空 | z 高度未对齐 | 脚本已内置 ego2img 修正 |
| AR 线条横在路面 | 轴序未交换 | 脚本已内置 `(m1,-m0)` 修正 |
| 视频帧与检测错位 | input-video 与 pkl 帧数不符 | 让脚本自动重新生成，勿手动拼 404 帧视频 |
| `dets 0/15` | 检测在自车后方 | 正常；用 7.1 的 6 相机 BEV 全景看后方 |

---

## 6. 交付文件清单

| 文件 | 位置（WSL） | 作用 |
|---|---|---|
| 自定义 pkl 脚本 | `/home/wayne/maptr2_work/scripts/build_custom_infos.py` | 4 种筛选模式生成 info pkl |
| 单相机 pkl 脚本 | `/home/wayne/maptr2_work/scripts/build_front_only_pkl.py`（源在 Win 工作区） | 生成 CAM_FRONT-only pkl |
| AR demo 脚本 | `/home/wayne/maptr2_work/demo/maptr2_ar_demo.py` | 推理 + AR 投影，支持 `--front-only` |
| 默认 mini pkl | `/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl` | 242 帧基线 |
| 全集 pkl | `/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_custom.pkl` | 404 帧全集 |
| 样例 pkl | `/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_sample60.pkl` | 均匀抽样 60 帧 |
| AR 视频 | `/home/wayne/maptr2_work/outputs/demo_ar.mp4` | 6 相机推理 + 前视投影（默认） |
| 单相机视频 | `/home/wayne/maptr2_work/outputs/demo_ar_front.mp4` | 前视单相机推理 + 投影 |
