# MapTRv2 自定义（非 nuScenes）视频接入与推理配置手册

> 目标：把**自己采集的视频**（不是 nuScenes mini 里的图片）接进已验证的 E1 链路，正确跑出 MapTRv2 推理 + 前视 AR 投影。
> 覆盖两种方式：**A 六路环视相机**、**B 单前视相机**。
> 全部命令为**命令行级、绝对路径**，可直接复制；运行环境写在第 0 章，踩坑集中在第 7 章。
> 本文与 `MapTRv2_操作手册.md`（7.2 原理）、`MapTRv2_数据集制作与AR可视化流程.md`（pkl 结构）、`MapTRv2_脚本清单与验证操作顺序.md`（验证顺序 E / J）配套。

---

## 0. 运行环境前置（必须先确认）

| 项 | 值 |
|---|---|
| WSL 发行版 | `UniAD`（`wsl -d UniAD`），不要用过时的 `Ubuntu` |
| conda 环境 | `MapTRv2`：Python 3.8.20 / torch 1.9.1+cu111 / mmcv-full 1.4.0 / numpy 1.24 |
| 工作根 | `/home/wayne/maptr2_work` |
| MapTR 仓库根 | `/home/wayne/maptr2_work/third_party/MapTR`（**所有推理命令必须从此目录运行**，`projects` 包 import 依赖 cwd） |
| 权重 | `/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth`（463 MB，6 相机环视训练） |
| config | `/home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py` |
| AR 主脚本 | `/home/wayne/maptr2_work/demo/maptr2_ar_demo.py` |
| 本文新增脚本 | `/home/wayne/maptr2_work/scripts/build_custom_video_infos.py`（Windows 源 `C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/build_custom_video_infos.py`） |
| Windows 源目录 | `C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/` |
| GPU | RTX 4080 (sm_89)；`torch.inverse` 已由 AR 脚本 patch 到 CPU 规避 cuSOLVER 报错 |

**环境自检（一条命令）**：

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python -c 'import torch,mmcv, cv2; print(\"torch\",torch.__version__,\"cuda\",torch.cuda.is_available(),\"mmcv\",mmcv.__version__,\"cv2\",cv2.__version__)' && ls -lh /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth /home/wayne/maptr2_work/scripts/build_custom_video_infos.py"
```

预期 `torch 1.9.1+cu111 cuda True mmcv 1.4.0` + 权重 463 MB + 脚本存在。

---

## 1. 结论先行：模型到底读什么（最容易误解的一点）

**MapTRv2 不接受 mp4 作为推理输入。** `maptr2_ar_demo.py` 把 `--info-pkl` 塞进 `cfg.data.test.ann_file`，dataset 逐帧从 pkl 里取 `cams[*].data_path` 指向的**图片文件**，用 `mmcv.imread` 读入，再送进模型。

因此 `--input-video` 有三种角色，**默认不是推理输入**：

| 用法 | `--input-video` 的作用 | 帧数与 pkl 不一致时 |
|---|---|---|
| 默认（E1 行为） | 只做**帧数对齐校验**；输出视频底图取自 pkl 的 `CAM_FRONT` 图片 | **脚本会用 pkl 图片重新生成并覆盖该路径** |
| 加 `--no-autogen` | 只做校验，禁止覆盖 | 直接报错退出 |
| 加 `--video-as-background`（本次新增） | **逐帧作为 AR 输出底图**，隐含 `--no-autogen` | 直接报错退出，绝不覆盖你的视频 |

> 所以「用自己的视频」的正确姿势是：**视频 → 拆成逐帧图片 → 写进 info pkl 的 `data_path` → 用 pkl 推理**。
> 想让画面也用你的视频帧，再显式加 `--video-as-background`。

**四类数据的必要性**：

| 类别 | 内容 | 是否必需 | 说明 |
|---|---|---|---|
| ① 图像帧 | 6 路或 1 路逐帧 jpg | ✅ 必需 | 模型真正的输入；**必须拆帧** |
| ② 相机标定 | 每相机 K、`sensor2lidar`、`sensor2ego`、`ego2global` + 顶层 `lidar2ego` | ✅ 必需 | 决定 BEV 特征采样与 AR 投影；**没有真实标定，BEV 检测仍能出，但 AR 线条必然错位** |
| ③ 占位元数据 | `token` / `scene_token` / `timestamp` / `frame_idx` / `can_bus` / `sweeps` / `annotation` / `map_location` | ✅ 必需（可占位） | dataset 会直接索引，缺字段会 `KeyError`；单帧推理不依赖其真实值 |
| ④ 地图 GT / 评估文件 | `map_ann_file`、`nuscenes_map_anns_val.json`、map expansion | ❌ 不需要 | demo 已 `tp.pop("map_ann_file", None)`；`annotation` 给空 dict 即可 |

**必须先接受的现实**：权重是在 nuScenes 6 相机（1600×900、新加坡/波士顿）上训练的。自采视频属于分布外输入——场景、相机型号、内参、安装高度、曝光不同，检测数量与置信度会下降。本文保证的是**链路跑通 + 几何正确**，不保证精度。

---

## 2. info pkl 字段清单（6 路 / 单前视通用）

### 2.1 顶层结构

```
dict
├── infos: list[N]                 # 每帧一个 dict，顺序 = 视频帧顺序
└── metadata: {"version": "custom"}
```

### 2.2 每帧 `infos[i]` 必需字段

| 字段 | 类型 | 谁消费 / 作用 | 自采数据怎么填 |
|---|---|---|---|
| `token` | str | `sample_idx`，唯一 ID | `"custom_%06d" % i` |
| `scene_token` | str | 场景 ID | `"custom_scene"` 固定即可 |
| `prev` / `next` | str | 样本拓扑；`queue_length=1` 单帧推理不用 | 相邻 token 或 `""` |
| `frame_idx` | int | 帧序号 | `i` |
| `timestamp` | int (微秒) | 时间戳 | `int(i * 1e6 / fps)` |
| `lidar_path` | str | 点云路径，本 demo 不用 | `""` 占位 |
| `sweeps` | list | 历史帧，单帧推理不用 | `[]` |
| `can_bus` | ndarray (18,) float64 | **模型 MLP 输入 / 时序 BEV**；dataset 会 in-place 覆盖 `[:3]`、`[3:7]`、`[-2]`、`[-1]` | 全 0；**每帧必须是独立数组**（见 §7 踩坑） |
| `ego2global_translation` | list[3] | 自车→全局平移，写回 `can_bus`，影响 MLP | 无 GPS 填 `[0,0,0]` |
| `ego2global_rotation` | list[4] `[w,x,y,z]` | 同上；`patch_angle` 由它算 | 无航向填 `[1,0,0,0]` |
| `lidar2ego_translation` | list[3] | 构造 4×4 `lidar2ego`，AR 贴地修正要用 | **必须给真实值**（或借 nuScenes 模板） |
| `lidar2ego_rotation` | list[4] `[w,x,y,z]` | 同上 | `[1,0,0,0]` 或模板值 |
| `map_location` | str | dataset 直接索引；test 模式不查地图 | `"custom"` 占位即可 |
| `annotation` | dict | **`CustomNuScenesOfflineLocalMapDataset.get_data_info` 在 test 模式也读**（源码行 1347） | `{"divider":[],"ped_crossing":[],"boundary":[],"centerline":[]}` |
| `cams` | dict（**有序**） | 核心：图像路径 + 标定 | 见 §2.3 |

### 2.3 每个相机 `cams[cam]` 必需字段

| 字段 | 类型 | 用途 / 消费位置 |
|---|---|---|
| `data_path` | str | **推理图像路径**；`LoadMultiViewImageFromFiles` 直接 `mmcv.imread`（`loading.py:56-60`），**不拼 `data_root`** → 建议写绝对路径 |
| `cam_intrinsic` | ndarray (3,3) float64 | 原始分辨率内参 K；用于 `lidar2img`、`camera_intrinsics` |
| `sensor2lidar_rotation` | ndarray (3,3) | 相机→LiDAR 旋转；`lidar2img` 由它 + K 算出（dataset 行 1293-1310） |
| `sensor2lidar_translation` | ndarray (3,) | 相机→LiDAR 平移 |
| `sensor2ego_rotation` | list[4] `[w,x,y,z]` | 构造 `camera2ego`，进模型 MLP（encoder.py:267-294） |
| `sensor2ego_translation` | list[3] | 同上 |
| `ego2global_rotation` | list[4] | **每个相机里也要有一份**，offlinemap 版用它构造 `camego2global`（行 1326-1328） |
| `ego2global_translation` | list[3] | 同上 |
| `type` / `sample_data_token` / `timestamp` | str/int | 可选占位 |

### 2.4 源码出处（核对用，绝对路径）

| 事实 | 文件:行 |
|---|---|
| pkl 字段逐项读取、两套外参与 K 的组装 | `/home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py:1239-1368` |
| 图像路径直接 `imread`，不拼 root | `.../datasets/pipelines/loading.py:56-60` |
| 固定 0.5 缩放并左乘更新 `lidar2img` | `.../datasets/pipelines/transform_3d.py:348-379` |
| 模型实际用 `lidar2img` / `camera2ego` / `camera_intrinsics` | `.../maptr/modules/encoder.py:237-294`（另有 654-712、916-947 同类分支） |
| `can_bus` 用于时序 BEV | `.../maptr/detectors/maptrv2.py:340-347` |
| config 的 test pipeline | `.../projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py`（`type=CustomNuScenesOfflineLocalMapDataset`，`queue_length=1`，`RandomScaleImageMultiViewImage scales=[0.5]`，`img_scale=(1600,900)`，`PadMultiViewImage size_divisor=32`） |

`maptr2_ar_demo.py` 在 `build_pipeline()` 里覆盖：`cfg.data.test.ann_file = --info-pkl`、`pop("map_ann_file")`、`test_mode=True`。

---

## 3. 标定参数怎么填（决定 AR 是否贴合）

1. **坐标系必须与 nuScenes 一致**：ego = `(x 前向, y 左向, z 向上)`；相机光学系 = `(x 右, y 下, z 前)`。四元数一律 `[w, x, y, z]`（**不是** `[x,y,z,w]`）。
2. **两套外参必须自洽**：`sensor2ego = lidar2ego @ sensor2lidar`。若只填一套、另一套乱填，模型 BEV 采样与 AR 投影会互相矛盾。
3. **`cam_intrinsic` 必须是原始分辨率的 K**（`fx, fy, cx, cy`）。pipeline 自己会做 `0.5` 缩放并 `scale_factor @ lidar2img`；**不要**提前把 K 除以 2。
4. **`lidar2ego` 必须给真实值**：AR 脚本用 `ego2img = lidar2img @ inv(lidar2ego)` 把地面点贴回地平面；填错会出现「线条悬空」。
5. **6 相机顺序必须与训练一致**（`cams` 是 dict，Python 3.7+ 保序，dataset 按 `items()` 迭代）：

   ```
   CAM_FRONT → CAM_FRONT_RIGHT → CAM_FRONT_LEFT → CAM_BACK → CAM_BACK_LEFT → CAM_BACK_RIGHT
   ```

   顺序错 = 模型看到错位的视角 = 检测质量崩塌。相机 key 名也必须完全用上面 6 个。
6. **`can_bus` 18 维**：`[0:3]` 位置、`[3:7]` 四元数、`[-2]` 航向弧度、`[-1]` 航向角度会被 dataset 覆盖；中间的速度/加速度/转向等保持你填的值。全 0 是合理占位。
7. **没有真实标定怎么办**（三选一，按诚实程度排序）：
   - 有自车标定 → 按上面约定换算后填入（**唯一能得到正确 AR 的方式**）。
   - 只想验证链路 → 用 `--export-calib` 借 nuScenes mini 的真实标定做模板；**画面与标定不匹配，线条会明显错位**，只能证明「能跑」。
   - 只想看 BEV 检测结果 → 用 `dump_model_output.py` 输出 `pts_3d` JSON，不画 AR，避开标定问题。

---

## 4. 方式 A：六路环视相机（完整命令）

> 示例路径 `/home/wayne/maptr2_work/inputs/custom_run1/` 与 6 个 `raw/CAM_*.mp4` 请替换成你的真实文件。
> **必须 6 路同步、同帧率、同帧数**；如果只有一段环视拼接视频，先按视角切出 6 路，否则不能做 6 相机推理（请改用方式 B）。

### A1 建目录

```bash
wsl -d UniAD bash -lc "mkdir -p /home/wayne/maptr2_work/inputs/custom_run1/raw /home/wayne/maptr2_work/inputs/custom_run1/frames /home/wayne/maptr2_work/outputs"
```

### A2 拆帧（6 条 ffmpeg，绝对路径）

```bash
wsl -d UniAD bash -lc "for CAM in CAM_FRONT CAM_FRONT_RIGHT CAM_FRONT_LEFT CAM_BACK CAM_BACK_LEFT CAM_BACK_RIGHT; do mkdir -p /home/wayne/maptr2_work/inputs/custom_run1/frames/\$CAM; ffmpeg -y -loglevel error -i /home/wayne/maptr2_work/inputs/custom_run1/raw/\$CAM.mp4 /home/wayne/maptr2_work/inputs/custom_run1/frames/\$CAM/%06d.jpg; done && for CAM in CAM_FRONT CAM_FRONT_RIGHT CAM_FRONT_LEFT CAM_BACK CAM_BACK_LEFT CAM_BACK_RIGHT; do echo -n \"\$CAM: \"; ls /home/wayne/maptr2_work/inputs/custom_run1/frames/\$CAM | wc -l; done"
```

判据：6 行数字**完全相同**。文件名必须是 `%06d.jpg`（`000000.jpg` 起），脚本按这个格式找帧。

> 一步到位替代：写好 calib.json 后，可在 A4 的生成 pkl 命令后追加
> `--videos CAM_FRONT=/home/wayne/maptr2_work/inputs/custom_run1/raw/CAM_FRONT.mp4,...`（6 路逗号分隔），
> 脚本内部调用 ffmpeg 拆帧并校验帧数，不再需要上面的 6 条命令。

### A3 写标定 `/home/wayne/maptr2_work/inputs/custom_run1/calib.json`

先导出一份可改的模板（借 mini 真实标定，只作结构参考）：

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_custom_video_infos.py --export-calib --mode 6cam --nframes 1 --mini-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl --frames-root /home/wayne/maptr2_work/inputs/custom_run1/template_frames --calib /home/wayne/maptr2_work/inputs/custom_run1/calib.json --fps 10"
```

然后按 §3 把 6 个相机的 `cam_intrinsic` / `sensor2lidar_*` / `sensor2ego_*` / `ego2global_*` 与顶层 `lidar2ego_*` 换成自车真实标定（JSON 结构见脚本文档字符串）。**A2 之前必须先写好 calib.json**，否则会报文件不存在。

> **顺序不可颠倒**：A3 的 `--export-calib` 会**覆盖** `calib.json`。若你已手写好自车真实标定，
> 不要重跑 A3，直接从 A4 开始；模板只是结构参考，必须按 §3 换成自车标定。

### A4 生成 info pkl + 封装前视对齐视频

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_custom_video_infos.py --mode 6cam --frames-root /home/wayne/maptr2_work/inputs/custom_run1/frames --calib /home/wayne/maptr2_work/inputs/custom_run1/calib.json --out /home/wayne/maptr2_work/data/nuscenes/custom_run1_infos.pkl --fps 10 && ffmpeg -y -loglevel error -framerate 10 -i /home/wayne/maptr2_work/inputs/custom_run1/frames/CAM_FRONT/%06d.jpg -c:v libx264 -pix_fmt yuv420p /home/wayne/maptr2_work/inputs/custom_run1/cam_front.mp4"
```

### A5 推理 + AR（用你的视频帧作底图）

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/third_party/MapTR && export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR && python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py --info-pkl /home/wayne/maptr2_work/data/nuscenes/custom_run1_infos.pkl --input-video /home/wayne/maptr2_work/inputs/custom_run1/cam_front.mp4 --out /home/wayne/maptr2_work/outputs/custom_run1_ar.mp4 --video-as-background --score-thresh 0.3 --fps 10 --label"
```

判据：日志 `input video OK: ... (N frames)`、`drawing on --input-video frames`、`DONE: N frames, avg M projected dets/frame`。先用 `--max-frames 5` 冒烟再跑全量。

---

## 5. 方式 B：单前视相机（完整命令）

### B1 拆帧 + 生成单相机 pkl

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_custom_video_infos.py --mode front --frames-root /home/wayne/maptr2_work/inputs/custom_run1/frames --calib /home/wayne/maptr2_work/inputs/custom_run1/calib.json --out /home/wayne/maptr2_work/data/nuscenes/custom_run1_front.pkl --videos CAM_FRONT=/home/wayne/maptr2_work/inputs/custom_run1/raw/CAM_FRONT.mp4 --fps 10"
```

`--mode front` 会把 `cams` 裁成只含 `CAM_FRONT`，输出文件名带 `_front.pkl`（**这个后缀很重要**：AR 脚本 `--front-only` 检测到 `_front.pkl` 会直接复用，不再重复裁剪）。

### B2 封装对齐视频

```bash
wsl -d UniAD bash -lc "ffmpeg -y -loglevel error -framerate 10 -i /home/wayne/maptr2_work/inputs/custom_run1/frames/CAM_FRONT/%06d.jpg -c:v libx264 -pix_fmt yuv420p /home/wayne/maptr2_work/inputs/custom_run1/cam_front_only.mp4"
```

### B3 推理 + AR

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/third_party/MapTR && export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR && python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py --info-pkl /home/wayne/maptr2_work/data/nuscenes/custom_run1_front.pkl --input-video /home/wayne/maptr2_work/inputs/custom_run1/cam_front_only.mp4 --out /home/wayne/maptr2_work/outputs/custom_run1_ar_front.mp4 --front-only --video-as-background --score-thresh 0.3 --fps 10 --label"
```

`--front-only` 会自动 patch `MapTRv2.extract_img_feat`：官方代码在 `batch==1` 时 `img.squeeze_()` 把 `[1,1,3,H,W]` 挤成 3D，单相机必然报 `Expected 4-dimensional input`。脚本改成 `reshape` 保留相机维度。

**代价**（实测）：权重是 6 相机训练的，单目是分布外输入——检测数从约 8.4/帧降到 5.4/帧，置信度下降（divider 0.42 vs 0.95），侧后方元素物理不可见。

---

## 6. 已实测的等价性自验证（2026-12-09，本机 ✅）

没有自采视频也能证明「字段清单完整」：用 `--export-calib` 从 mini 前 5 帧导出真实标定 + 把图片复制到**全新的绝对路径**（与 nuScenes 目录解耦），生成一个"自定义风格" pkl，再跑 AR。若结果与 E1 一致，说明必需字段一个不缺。

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_custom_video_infos.py --export-calib --mode 6cam --nframes 5 --mini-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl --frames-root /home/wayne/maptr2_work/inputs/custom_smoke/frames --calib /home/wayne/maptr2_work/inputs/custom_smoke/calib.json --fps 10 && python /home/wayne/maptr2_work/scripts/build_custom_video_infos.py --mode 6cam --frames-root /home/wayne/maptr2_work/inputs/custom_smoke/frames --calib /home/wayne/maptr2_work/inputs/custom_smoke/calib.json --out /home/wayne/maptr2_work/data/nuscenes/custom_smoke_infos.pkl && python /home/wayne/maptr2_work/scripts/build_custom_video_infos.py --mode front --frames-root /home/wayne/maptr2_work/inputs/custom_smoke/frames --calib /home/wayne/maptr2_work/inputs/custom_smoke/calib.json --out /home/wayne/maptr2_work/data/nuscenes/custom_smoke_front.pkl"
```

```bash
# 6 路（与 E1 同场景同标定，路径全换成自定义目录）
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/third_party/MapTR && export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR && python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py --info-pkl /home/wayne/maptr2_work/data/nuscenes/custom_smoke_infos.pkl --input-video /home/wayne/maptr2_work/inputs/custom_smoke/cam_front.mp4 --out /home/wayne/maptr2_work/outputs/custom_smoke_ar.mp4 --max-frames 5 --score-thresh 0.3 --fps 10 --label && python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py --info-pkl /home/wayne/maptr2_work/data/nuscenes/custom_smoke_front.pkl --input-video /home/wayne/maptr2_work/inputs/custom_smoke/cam_front_only.mp4 --out /home/wayne/maptr2_work/outputs/custom_smoke_ar_front.mp4 --front-only --max-frames 5 --score-thresh 0.3 --fps 10 --label"
```

**实测结果**：

| 配置 | 帧数 | avg 投影检测/帧 | 结论 |
|---|---|---|---|
| 自定义风格 pkl，6 路 | 5 | **8.4** | 与 E1 一致 ✅ |
| 自定义风格 pkl，单前视 `--front-only` | 5 | **5.4** | 与既有单前视冒烟一致 ✅ |
| 同上 + `--video-as-background` | 5 | **8.4** | 新开关生效、不改变检测 ✅ |
| 同上，不加新开关（E1 默认路径） | 5 | **8.4** | 原有行为未回归 ✅ |

产物：`/home/wayne/maptr2_work/outputs/custom_smoke_ar.mp4`、`custom_smoke_ar_front.mp4`、`custom_smoke_ar_bkg.mp4`。

---

## 7. 踩坑清单（按出现概率排序）

| # | 现象 | 根因 | 解决 |
|---|---|---|---|
| 1 | 直接把 mp4 传给 `--info-pkl` 或以为 `--input-video` 是推理输入 | 模型只吃 pkl 里的图片文件 | 先拆帧 → 造 pkl；`--input-video` 只是底图/对齐 |
| 2 | 自己的视频被悄悄替换 | 帧数 ≠ pkl 帧数时脚本自动用 pkl 图片重生成 | 加 `--video-as-background`（隐含 `--no-autogen`）或 `--no-autogen`；帧数严格对齐 |
| 3 | `KeyError: 'annotation'` / `'map_location'` / `'ego2global_rotation'` | offlinemap dataset 在 **test 模式也读**这些字段 | 全部补齐；`annotation` 给空 dict，`map_location` 给 `"custom"`，每个 cam_info 也带 `ego2global_*` |
| 4 | 检测结果逐帧漂移/异常 | `can_bus` 被 dataset **in-place 修改**，多帧共用同一个 ndarray 会互相污染 | 每帧 `can_bus.copy()`（脚本已实现） |
| 5 | AR 线条整体偏移/缩放错 | `cam_intrinsic` 填成了缩放后（÷2）的 K | 填**原始分辨率** K，pipeline 自己做 0.5 缩放 |
| 6 | AR 线条悬空 | `lidar2ego` 填错，贴地修正失效 | 用真实 `lidar2ego_translation/rotation` |
| 7 | 检测质量崩塌 | 6 路相机 key 名或顺序与训练不一致 | 严格按 §3.5 的顺序与命名 |
| 8 | 四元数导致姿态反了 | 写成 `[x,y,z,w]` | nuScenes / mmdet3d 是 `[w,x,y,z]` |
| 9 | 图像读不到 | `data_path` 写成相对路径且 cwd 不对（`mmcv.imread` 直接按 cwd 解析） | **一律写绝对路径**；推理时 `cd` 到 MapTR 仓库根 |
| 10 | `numpy._core` / pickle 加载报错 | 用 base 环境（numpy 2.x）生成或加载 pkl | 全程 `conda activate MapTRv2`（numpy 1.24） |
| 11 | 单前视报 `Expected 4-dimensional input` | 官方 `img.squeeze_()` | 加 `--front-only`，并把 pkl 命名成 `*_front.pkl` |
| 12 | 投影轻微上下偏差 | 分辨率不是 1600×900；`sx=W/iw, sy=H/ih` 假设线性缩放 + pad | 尽量保持 1600×900 / 16:9；否则需按 `img_shape` 重新推导缩放 |
| 13 | 有检测但线条完全不在车道上 | 用借来的 nuScenes 标定套自采画面；或自采相机安装高度/俯仰不同 | 换自车真实标定；只想看结果就用 `dump_model_output.py` 输出 BEV JSON |
| 14 | 6 路里某一路帧数不同 | 视频不同步 | 脚本会报 `frame count mismatch`；先对齐帧数再重跑 |

---

## 8. 验证操作顺序 J（命令级，与总索引 §4 衔接）

| 步 | 做什么 | 命令出处 | 判据 |
|---|---|---|---|
| J0 | 环境自检 | §0 | `cuda True`、权重 463 MB、脚本存在 |
| J1 | 导出标定模板 + 复制 5 帧（等价性夹具） | §6 第一条 | `copied 30 frames (5 frames x 6 cams)`、`WROTE calib template` |
| J2 | 生成 6 路 / 单前视自定义风格 pkl | §6 第一条 | `WROTE ... : 5 frames, 6 cams` / `1 cams` |
| J3 | 冒烟对比 E1 | §6 第二条 | `avg 8.4`（6 路）、`avg 5.4`（单前视） |
| J4 | 换成自己的 6 路 / 单路视频 | §4 A2-A5 或 §5 B1-B3 | `input video OK (N frames)`、`DONE: N frames` |
| J5 | 抽帧目视 | `ffmpeg -ss 3 -i /home/wayne/maptr2_work/outputs/custom_run1_ar.mp4 -frames:v 1 /home/wayne/maptr2_work/outputs/custom_check.jpg` | 彩色线贴合车道线/路缘，无悬空、无横置 |

> J1~J3 已在本机 ✅ 实跑；J4/J5 需要你的自采视频与真实标定，属于「待实机」，不伪装成已完成。

---

## 9. 交付文件清单

| 文件 | 位置 | 作用 |
|---|---|---|
| `build_custom_video_infos.py` | `C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/` + `/home/wayne/maptr2_work/scripts/` | 从自采视频/帧 + calib.json 生成 info pkl；`--export-calib` 导出标定模板与自验证夹具 |
| `maptr2_ar_demo.py`（本次更新） | 同上根 + `/home/wayne/maptr2_work/demo/` | 新增 `--video-as-background`（隐含 `--no-autogen`），让自定义视频真正作为 AR 底图 |
| `calib.json` 模板 | `/home/wayne/maptr2_work/inputs/custom_smoke/calib.json` | 可直接改写成自车标定 |
| 自定义风格样例 pkl | `/home/wayne/maptr2_work/data/nuscenes/custom_smoke_infos.pkl`（6 路）/ `custom_smoke_front.pkl`（单前视） | J1~J3 验证产物，5 帧 |
| 验证视频 | `/home/wayne/maptr2_work/outputs/custom_smoke_ar*.mp4` | J3 产物 |
| 本文 | 工作区根 + WSL `docs/` | 配置清单与命令流程 |
