# MapTRv2 部署操作手册（推理验证 → Orin 部署 → 规控接口 → AR 验证）

> 配套文档：算法与环境细节见 `MapTRv2_操作手册.md`（同目录）。本手册只讲**部署链路**，所有命令均为命令行级、绝对路径、标注运行环境。
>
> 版本：2026-12-09　|　适用范围：本地 WSL 开发机验证 + Jetson Orin 嵌入式部署

---

## 0. 运行环境与路径约定（先读，所有命令都依赖它）

### 0.1 三套环境，别混用

| 环境 | 系统/设备 | Python/工具 | 用途 | 本手册哪里用 |
| --- | --- | --- | --- | --- |
| **A. 本地 WSL**（已就绪） | WSL Ubuntu 22.04，RTX 4080 Laptop（**sm_89**） | conda `MapTRv2`：Python 3.8 + torch 1.9.1+cu111 + mmcv 1.4.0 | 推理验证、输出解析、AR 可视化、ONNX 导出尝试 | 第 1、4 章；第 2 章导出 |
| **B. Orin 目标机**（待接入） | Jetson Orin（**sm_87**），JetPack 5.x/6.x | TensorRT 8.x，C++17，Eigen3，ROS2 | engine 推理、C++ 后处理、结果输出规控 | 第 2、3、4 章 |
| **C. Windows 宿主** | Win11 + Git Bash | 仅文件编辑/查看 | 编辑脚本、看视频 | 全程辅助 |

> **重大约束 1**：本机 GPU 是 **sm_89**（RTX 4080），Orin 是 **sm_87**。在本机编译的 CUDA kernel / TensorRT engine **不能直接拷到 Orin**——必须**在 Orin 上重新构建 engine**。
>
> **重大约束 2**：本机**未安装** ONNX / onnxruntime / TensorRT / trtexec（实测 `find_spec` 全 False）。第 2 章的导出命令是**标准流程**，需要你在 Orin 或装了工具链的机器上执行；本手册会明确标注哪些步骤本机已验证、哪些待实机验证。
>
> **重大约束 3**：MapTRv2 官方仓库**没有** ONNX/TensorRT 导出脚本（已搜遍仓库）。模型含 `CustomMSDeformableAttention`、`LSSTransform` 等自定义算子，导出有真实难度——第 2 章给出务实的分层方案，不隐瞒风险。

### 0.2 绝对路径速查表（复制即用）

| 对象 | 绝对路径 |
| --- | --- |
| WSL 工作根 | `/home/wayne/maptr2_work` |
| MapTR 仓库根 | `/home/wayne/maptr2_work/third_party/MapTR` |
| 权重 | `/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth` |
| mini info pkl | `/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl` |
| 配置 | `/home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py` |
| 输入视频（帧对齐） | `/home/wayne/maptr2_work/inputs/cam_front_mini.mp4` |
| 本地 AR 视频 | `/home/wayne/maptr2_work/outputs/demo_ar.mp4` |
| C++ 后处理工程 | `/home/wayne/maptr2_work/cpp_postprocess` |
| 部署配套脚本 | `/home/wayne/maptr2_work/deploy`（本手册新建） |
| Windows 源目录 | `C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30` |

### 0.3 每条命令的运行环境标注约定

- `【WSL-A】`：本地 WSL，需先 `source .../conda.sh && conda activate MapTRv2`
- `【Orin-B】`：Jetson Orin 目标机
- `【Win-C】`：Windows Git Bash

---

## 1. 第一阶段：本地推理验证 + 输出解析 + 可视化（已在 WSL-A 验证通过）

### 1.1 一键推理并生成 AR 视频

**【WSL-A】**（环境：MapTRv2 conda，从仓库根执行）

```bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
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
```

> **实测（2026-12-09）**：全量 242 帧、60.3 秒、平均 6.9 投影检测/帧，输出 `demo_ar.mp4` 42 MB。冒烟加 `--max-frames 5 --out .../demo_ar_smoke.mp4`（约 1.4 秒）。
>
> 脚本内置 `torch.inverse` → CPU patch（规避 torch1.9 cuSOLVER 与新驱动的兼容问题），无需外部 wrapper。
>
> `--input-video` 的帧必须与 pkl 的 242 帧**同顺序同帧数**；缺失或不符时脚本自动从 pkl 的图像路径重新生成，保证视频帧↔推理帧对齐。

### 1.2 模型输出内容深入解析（本章重点）

模型跑完一帧后，核心结果在 `result[0]["pts_bbox"]`。这是**所有下游处理的数据源头**，必须逐字段吃透。

**【WSL-A】** 用下面的探针 dump 一帧的完整输出结构（脚本见 `deploy/dump_model_output.py`）：

```bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
python /home/wayne/maptr2_work/deploy/dump_model_output.py \
  --config /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \
  --checkpoint /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl \
  --out /home/wayne/maptr2_work/outputs/dump_frame0.json \
  --frame 0 --score-thresh 0.3
```

#### 1.2.1 输出张量的三层结构

`result` 是 `list[batch]`，每帧一个 dict。`result[0]` 的键与含义：

| 键 | 形状 | 含义 |
| --- | --- | --- |
| `pts_bbox` | dict | 地图元素检测结果（主输出） |
| `img_metas` | — | 该帧标定信息（在 `data` 里，非 result） |

`pts_bbox` 内部（**这是要传给后处理的原始数据**）：

| 字段 | 形状 | dtype | 含义 |
| --- | --- | --- | --- |
| `pts_3d` | `(N, 20, 2)` | float32 | N 个地图元素，每条 20 个折线点，坐标 `(m0, m1)` |
| `scores_3d` | `(N,)` | float32 | 每个元素的置信度 0~1 |
| `labels_3d` | `(N,)` | int64 | 类别：0=divider, 1=ped_crossing, 2=boundary, 3=centerline |

#### 1.2.2 `pts_3d` 的坐标系（三个坑，全部验证过）

这是最容易出错的地方，逐条说明：

1. **轴序**：`pts_3d` 存的是 `(m0, m1)`，**不是** ego 的 `(x,y)`。
   - `m0` = 横向，范围 ±15 m（`point_cloud_range` 第 0/3 位），**正值指向自车右侧**
   - `m1` = 纵向，范围 ±30 m（第 1/4 位），**正值指向前方**
   - ego 系是 `(x=前, y=左)`，所以正确映射：`ego_x = m1, ego_y = -m0`。直接喂 `(m0,m1)` 会让车道线**横在路面**（90° 旋转 bug，已修）。

2. **高度**：`pts_3d` 的 z=0（地面），表示 BEV 平面投影。做前视图 AR 时，`lidar2img` 期望的是 LiDAR 系点（原点比地面高 **1.863 m**），必须 `ego2img = lidar2img @ inv(lidar2ego)`，否则线条**悬在半空**（已修）。

3. **点数固定 20**：每条折线固定 20 个点（训练时采样），后处理的 RDP 简化会把它降到实际需要的点数（4~31 不等的 GT 对照）。

#### 1.2.3 从原始张量到世界坐标（数据流全链路）

```
模型输出 pts_3d (N,20,2)  [m0,m1, BEV 平面]
   │
   ├─ ① 阈值过滤: scores_3d >= 0.3  → 保留 N_keep 条
   │
   ├─ ② 轴变换: (m0,m1) → (ego_x=m1, ego_y=-m0)
   │
   ├─ ③ ego→world: [wx,wy] = R(yaw)·[ego_x,ego_y] + [pose.x,pose.y]
   │     （yaw/pose 来自 pkl 的 ego2global_rotation/translation）
   │
   └─ ④ 结构化: Detection{label, score, pts_world(20,2), timestamp}
              → 交给第 8 章 C++ 后处理（去重/简化/跟踪/KF）
```

dump 脚本会把上面每一步的中间结果都写进 JSON，逐帧可对照。输出示例（第 0 帧前若干条）：

```json
{
  "frame": 0,
  "num_raw": 50,
  "num_kept": 12,
  "detections": [
    {"label": 0, "label_name": "divider", "score": 0.95,
     "pts_bev_first2": [[10.1,-30.0],[10.3,-13.2]],
     "pts_world_first2": [[411.2,1176.1],[411.4,1192.9]],
     "ego_pose": {"x":411.3,"y":1180.9,"yaw":-0.82}},
    ...
  ]
}
```

> **验证点**：`pts_world_first2` 应与 pkl 的 `annotation`（GT）在数值上接近（同一坐标系），这是判断解析是否正确的客观依据。

### 1.3 可视化验证（AR 投影到前视图）已在 1.1 完成

打开 `/home/wayne/maptr2_work/outputs/demo_ar.mp4` 即带标注视频：左侧前视原图叠加蓝色 divider / 红色 boundary / 橙黄 ped_crossing，左上角 `frame N | dets M/K`。

> 注意：部分帧 `M<K`（有检测没画全）是物理正确——前视相机只能看到前方（`z>0`），后方/侧后方检测被正确过滤。要看 6 相机全景用 `MapTRv2_操作手册.md` 7.1 的 `demo_mini.mp4`。

---

## 2. 第二阶段：导出 Orin 模型 + 嵌入式部署 + 连接后处理

> **⚠️ 本章为工程方案，非即开即用。** 本机无 TensorRT 工具链、无官方导出脚本、GPU 架构与 Orin 不同——以下步骤按"本机已验证 / 待实机验证"标注，请按顺序推进。

### 2.1 导出策略：先认清现实

MapTRv2 模型含以下**导出高风险算子**（从 config 实测）：

| 模块 | 风险点 | 应对 |
| --- | --- | --- |
| `LSSTransform` | 深度分布 + 视锥变换 + bev 池化 | 可能需要拆成插件 |
| `CustomMSDeformableAttention` | 自定义 deformable attention | TRT 需 plugin 或 fallback |
| `MapTRDecoder` + NMS-free coder | 后处理含 top-k / 阈值 | 建议后处理留在 C++ 侧 |

**务实分层方案**（推荐）：

```
[模型部分]  img → backbone(FPN) → transformer → BEV 特征 → head 原始输出张量
           → 导出 ONNX → TensorRT engine（Orin 上构建）
[后处理]    阈值/轴变换/去重/KF → 全部在 C++ 侧（第 8 章代码，已验证）
```

即：**只导出"出张量"的部分，后处理不进 engine**。这样避开了动态 top-k 等难导出的算子，也让后处理可独立迭代。

### 2.2 步骤 A：本机导出 ONNX（待安装 onnx 后验证）

**【WSL-A】** 先装导出依赖（当前环境没有）：

```bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
pip install onnx==1.12.0 onnxruntime==1.15.1   # torch1.9 兼容的 onnx opset 13
```

**【WSL-A】** 用 probe 脚本导出（新建 `deploy/export_onnx.py`）：

```bash
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
python /home/wayne/maptr2_work/deploy/export_onnx.py \
  --config /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \
  --checkpoint /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --out /home/wayne/maptr2_work/outputs/maptrv2.onnx \
  --opset 13
```

导出脚本做的事：加载模型 → `eval()` → 用 mini 一帧的 6 相机堆叠张量 `(1,6,3,H,W)` 作 dummy input → `torch.onnx.export` → `onnx.checker.check_model` 校验。

> **预期问题与处理**：
> - 若报 `CustomMSDeformableAttention` 相关 unsupported：opsat 提到 13，或在 config 里临时替换成普通 attention 导出（精度会变，需重评）。
> - 若导出成功但 ORT 推理结果对不上 PyTorch：用 `dump_model_output.py` 同一帧比对张量数值。
> - 导出是**实验性**的，MapTRv2 没有社区验证过的 ONNX 流程——这是本方案最大的技术风险，要有心理准备。

### 2.3 步骤 B：Orin 上构建 TensorRT engine（【Orin-B】待实机验证）

> engine **必须在 Orin 上构建**（sm_87），不能从本机拷。

**【Orin-B】** 用 `trtexec` 从 ONNX 构建（JetPack 自带 `/usr/src/tensorrt/bin/trtexec`）：

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=/home/wayne/maptr2_work/outputs/maptrv2.onnx \
  --saveEngine=/home/wayne/maptr2_work/outputs/maptrv2.engine \
  --fp16 \
  --workspace=4096 \
  --minShapes=img:1x6x3x480x800 \
  --optShapes=img:1x6x3x480x800 \
  --maxShapes=img:1x6x3x480x800
```

要点：
- `--fp16`：Orin 支持，提速明显；精度敏感场景先跑 FP32 对照。
- 动态 shape 按需开；本 demo 是固定 6 相机 800×480，先固定 shape 最稳。
- 构建可能耗时数分钟到数十分钟。

### 2.4 步骤 C：Orin C++ 推理 + 后处理连接（【Orin-B】）

**推理封装**（新建 `deploy/orin_trt_infer.cpp`）：加载 `.engine` → 反序列化 `ICudaEngine` → 创建 `IExecutionContext` → 在 GPU buffer 上异步推理 → 输出张量拷回 host。

**连接后处理**：推理输出的 `pts_3d/scores/labels` 直接喂给第 8 章的 C++ 后处理：

```cpp
// 伪代码：engine 输出 -> 结构化 -> 解析 -> 后处理
auto [pts_3d, scores, labels] = trt_infer(frame_imgs);       // 推理
Detection d = parser.parseMapElement(pts_3d[i], labels[i], scores[i], ego_pose);
auto map_elements = map_post.process(detections);            // 静态地图后处理
auto objects = tracker.step(detections, timestamp);          // 动态目标跟踪（若接了检测链路）
```

C++ 后处理工程路径：`/home/wayne/maptr2_work/cpp_postprocess`（本机已编译通过，无 GPU/Python 依赖，可直接拷到 Orin 用 g++ 重编）。**【Orin-B】** 重编：

```bash
cd /home/wayne/maptr2_work/cpp_postprocess
cmake -S . -B build && cmake --build build
./build/maptr2_pp   # 跑自检，见第 8 章实测输出
```

### 2.5 部署验证清单（逐条打勾）

| # | 项 | 环境 | 状态 |
| --- | --- | --- | --- |
| 1 | PyTorch 推理 + AR 视频 | WSL-A | ✅ 已验证 |
| 2 | 输出张量结构 dump | WSL-A | ✅ 已验证（第 1 章） |
| 3 | C++ 后处理编译+自检 | WSL-A | ✅ 已验证 |
| 4 | ONNX 导出 + 数值对齐 | WSL-A | ⬜ 待装 onnx 验证 |
| 5 | TensorRT engine 构建 | Orin-B | ⬜ 待实机 |
| 6 | C++ engine 推理 + 后处理串通 | Orin-B | ⬜ 待实机 |

---

## 3. 第三阶段：Orin 感知结果输出给下游规控模块（深入讲解）

### 3.1 输出什么：接口数据契约

规控需要的不是原始张量，而是**带 ID、带状态估计、带不确定度的结构化目标**。定义 `TrackedObject`（已在 `cpp_postprocess/include/types.hpp`）：

| 字段 | 类型 | 含义 | 规控用途 |
| --- | --- | --- | --- |
| `id` | int | 稳定跟踪 ID | 目标身份连续，避免规控抖动 |
| `label` | int | 类别 | 区分静态地图/动态目标 |
| `position` | (x,y) | 世界坐标位置 | 路径规划避障 |
| `velocity` | (vx,vy) | 速度 | 预测型规控、TTC 计算 |
| `acceleration` | (ax,ay) | 加速度 | 行为预测 |
| `std_pos/std_vel/std_acc` | 各 (2,) | 对应状态的**标准差** = √diag(P) | 风险评估、保守决策 |
| `confidence` | float | 检测置信度 | 可信度门控 |

> **为什么必须带协方差**：规控不能把感知当确定值。马氏距离 `d²=(z-μ)ᵀP⁻¹(z-μ)` 可做异常检测；`P` 对角线可作多传感器融合的加权依据。只给位置不给方差，规控只能拍脑袋设安全裕度。

### 3.2 输出形态：三种可选通道

| 通道 | 适用场景 | 实现 |
| --- | --- | --- |
| **ROS2 topic**（推荐） | 与 Autoware/Cartographer 集成 | 自定义 `MapElements.msg` / `TrackedObjects.msg`，发布到 `/perception/objects` |
| **UDP/ZMQ**（轻量） | 规控是独立进程、非 ROS | 结构化二进制/JSON 组包，定时推送 |
| **共享内存**（最低延迟） | 同机紧耦合 |环形缓冲 + 无锁队列 |

以 ROS2 为例（**【Orin-B】**），定义消息 `TrackedObjects.msg`：

```
std_msgs/Header header
TrackedObject[] objects
```

`TrackedObject.msg`：

```
int32 id
int32 label
float64[2] position
float64[2] velocity
float64[2] acceleration
float64[2] std_pos
float64[2] std_vel
float64[2] std_acc
float32 confidence
```

发布节点（新建 `deploy/orin_perception_publisher.cpp`）：订阅相机/推理触发 → 调用 C++ 后端 → 填充 msg → `publish()`。定时 10/20 Hz 与推理频率对齐。

### 3.3 时序与坐标对齐（容易翻车）

1. **时间戳**：用 ` ego_pose.timestamp`（微秒）统一标注，规控据此做时间对齐；不要用收到消息的本地时间。
2. **坐标系**：全部输出 **world 系**（第 1.2.3 节已转换），在 msg 的 `header.frame_id` 明确写 `map` 或 `odom`，与规控约定一致。
3. **延迟预算**：端到端 = 采集 + 推理 + 后处理 + 发布。推理占大头，后处理微秒级。规控通常要求 <100 ms，需在 Orin 实测。
4. **丢帧处理**：某帧检测为空时仍要发布（空 objects 数组），让规控知道"这一帧没看到目标"而非"通信断了"。

### 3.4 输出自检（【Orin-B】）

```bash
# 看发布的 topic 是否正常
ros2 topic echo /perception/objects
# 看频率
ros2 topic hz /perception/objects
# 录包回传开发机做离线验证
ros2 bag record /perception/objects /camera/image_raw
```

---

## 4. 第四阶段：Orin 感知结果在原始图像上的 AR 可视化验证

### 4.1 目的

验证"规控拿到的感知结果"是否**正确投影回真实道路**——这是端到端可信度的最后一道关。第 1 章的 AR 是本地 PyTorch 路径；本章验证的是 **Orin engine 推理 → C++ 后处理 → 输出**这条真实部署路径的结果。

### 4.2 推荐方案：数据回传 + 开发机离线 AR（最稳）

```
[Orin-B] 录制: 原始图像 + engine 输出张量 + ego_pose + C++ 后处理结果
   → ros2 bag / 自定义 bin 落盘
   → 拷贝到开发机
[WSL-A] 用 deploy/ar_validate_offline.py 回放 + 投影 + 生成 AR 视频
```

**【Orin-B】** 录制时必须保存投影所需的全部量：

| 需保存 | 用途 |
| --- | --- |
| 原始 6 相机图像（至少 CAM_FRONT） | AR 底图 |
| `pts_3d` / `scores` / `labels`（engine 输出） | 检测线段 |
| `ego2global` pose + `lidar2ego` + `cam_intrinsic` | 投影矩阵 |
| C++ 后处理的 `position/velocity/id` | 验证后处理结果 |

**【WSL-A】** 离线 AR 验证（复用第 1.2 的投影逻辑，改成读 Orin 回传数据）：

```bash
source /home/wayne/miniconda3/etc/profile.d/conda.sh
conda activate MapTRv2
cd /home/wayne/maptr2_work
python /home/wayne/maptr2_work/deploy/ar_validate_offline.py \
  --record-dir /home/wayne/maptr2_work/records/orin_run1 \
  --out /home/wayne/maptr2_work/outputs/demo_ar_orin.mp4 \
  --score-thresh 0.3 --fps 10 --label
```

脚本对每个回传帧：
1. 读检测线段（world 系）→ 用 `inv(ego2global)` 转回 ego → 用 `ego2img = lidar2img @ inv(lidar2ego)` 投影到前视图；
2. 用第 1.2.2 节的 `(m1,-m0)` 轴变换校验引擎输出的坐标系是否一致；
3. 叠加 C++ 后处理的跟踪 ID / 速度标签与协方差椭圆；
4. 输出 `demo_ar_orin.mp4`，逐帧与第 1 章本地结果对照。

### 4.3 备选方案：Orin 端侧 overlay（实时 but 工作量大）

在 Orin 上用 OpenCV/DRM 直接把线段画到图像流，输出到显示器或编码推流。优点实时，缺点要移植投影代码到 C++ 并处理 Orin 显示链路。建议**先用 4.2 离线方案验证正确性，再考虑端侧**。

### 4.4 验证通过的判据

| 判据 | 方法 |
| --- | --- |
| 线段贴地、沿车道纵向 | 抽帧看 AR 视频（复用第 1 章已确认的视觉标准） |
| engine 结果与 PyTorch 一致 | 同帧 `pts_3d` 数值对比（ONNX 对齐验证） |
| 后处理不引入偏移 | C++ `position` 投影 vs 原始线段投影对比 |
| ID 连续 | 回传序列里同一目标 ID 不跳变（第 8 章已验证逻辑） |
| 延迟达标 | `ros2 topic hz` + 端到端打点 |

---

## 5. 全流程速查（一张图记住）

```
[WSL-A] ① 推理验证+解析+AR  ✅ 已完成（第 1 章）
          ↓ dump 输出张量
[WSL-A] ② ONNX 导出（待验证）
          ↓ scp 到 Orin
[Orin-B] ③ trtexec → engine（sm_87 本地构建）
          ↓ C++ 推理 + 后处理（cpp_postprocess）
[Orin-B] ④ 发布 TrackedObjects 给规控（第 3 章）
          ↓ 录制回传
[WSL-A] ⑤ 离线 AR 验证（第 4 章）
```

## 6. 未完成项与风险（诚实清单）

| 项 | 状态 | 阻塞/风险 |
| --- | --- | --- |
| 本地推理/解析/AR | ✅ 完成 | — |
| C++ 后处理 | ✅ 完成 | — |
| ONNX 导出 | ⬜ 待验证 | 本机未装 onnx；模型含自定义算子，导出可能失败 |
| TensorRT engine | ⬜ 待实机 | 需 Orin + JetPack；自定义算子需 plugin |
| 规控接口 | 📐 设计完成 | 需与规控团队约定 msg 定义/坐标系 |
| Orin AR 验证 | 📐 方案完成 | 需实机录制回传数据 |

> 结论：第 1 章全链路已在本机跑通并验证；第 2~4 章是完整的工程路径，但依赖 Orin 实机与模型导出的技术攻关，属于**后续按清单推进**的工作，不是已交付成果。
