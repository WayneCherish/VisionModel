# MapTRv2：从 Python 本地推理到嵌入式 C++ 部署的链路对比详解

> 本文以 `maptr2_ar_demo.py` 为唯一主线，讲清三件事：Python 如何调用本地模型、如何把模型张量解析为有意义的检测结果、如何驱动 AR 可视化；再逐环节对照嵌入式 C++ 的实现，指出可复用部分与工程化差异。
>
> 所有结论均来自源码核对（`maptr2_ar_demo.py` 395 行、`cpp_postprocess/` 638 行、`MapTRv2_部署操作手册.md` 430 行），行号以本机 2026-12-16 版本为准。
>
> 运行环境：Windows → WSL `UniAD` → conda `MapTRv2`（Python 3.8 + torch 1.9.1+cu111 + mmcv-full 1.4.0），权重 `maptrv2_nusc_r50_24ep.pth`（484,938,157 B / 734 tensors）。

---

## 0. 核心结论（先读）

**一句话**：Python demo 与嵌入式 C++ 后处理**不是同一段代码的两种语言翻译，而是同一条数据契约的两个不同抽象层**。

- Python demo 吃的是 **L0-a 高层结果**：`result[0]["pts_bbox"]` 里的 `pts_3d (N,20,2)` 已经过 head + coder 的 `sigmoid → topk(50) → labels=idx%3 → 反归一化 → post_center_range` 处理，是**米制**折线点。demo 只做阈值过滤、轴变换、投影、绘制。
- 嵌入式 C++ 若直接接 TensorRT engine，吃的是 **L0-b 原始张量**：仍是 `[0,1]` 归一化值。**coder 的解码逻辑必须自己补**，这是两端最大的不可直接复用点（详见 §5）。
- 两端**共享**的东西是语义契约与坐标约定：`pts_3d` 三数组结构、`(m0,m1)→(m1,−m0)` 轴变换、0.3 阈值、类别编号 0/1/2。这些是移植时应当逐字节对齐的"接口常量"。
- 两端**分叉**的地方是消费目标：AR demo 走「ego → 图像平面」（`ego2img` + 透视除法）；C++ 后处理走「ego → world」（`R(yaw)·p + t`）。同一轴变换之后立即分道扬镳。

| 环节 | Python（本 demo） | 嵌入式 C++ | 可复用性 |
| --- | --- | --- | --- |
| 模型加载/推理 | `build_model` + `load_checkpoint` + `MMDataParallel` | TRT `ICudaEngine`/`IExecutionContext`（待实机） | ✗ 框架完全不同 |
| coder 解码 | mmdet3d `MapTRNMSFreeCoder` 自动完成 | 需手写 topk / 反归一化 | ✗ 最大缺口 |
| 阈值 + 轴变换 | numpy 掩码 + `(m1,−m0)` | `ModelParser::keep` + 同样轴变换 | ✓ 语义一致 |
| ego→world | 本 demo **不做**（只做投影） | `parseMapElement` 做 | △ C++ 独有能力 |
| 结构化 | dict + torch.Tensor | `Detection` / `Eigen::MatrixX2f` | △ 需转格式 |
| 后处理 | 参考实现 `maptr2_postprocess.py`（D-01 待修） | `MapPostProcessor` + `Tracker`（已编译） | ✓ 算法可移植 |
| AR 可视化 | `cv2.polylines` 直接出 mp4 | 无渲染层；回传离线 AR | ✗ 工程路径不同 |

---

## 1. Python 侧：以 `maptr2_ar_demo.py` 为例的三阶段

### 1.1 阶段一：加载并调用本地模型

**入口**：`build_pipeline(args)`，`maptr2_ar_demo.py:227-265`。

六个步骤，顺序不可颠倒：

1. **读配置与插件注入**（`:235-242`）
   `Config.fromfile(args.config)` → 若 `cfg.plugin=True`，把 `plugin_dir` 路径切成模块名并 `importlib.import_module`，注册 mmdet3d 自定义算子（MapTR 的 plugin 不 import 会导致 `build_model` 找不到类）。

2. **单相机补丁**（`:244-245`，仅 `--front-only`）
   `patch_single_camera()`（`:192-224`）替换 `MapTRv2.extract_img_feat`：官方实现在 `batch==1` 时 `img.squeeze_()` 会把 `[1,1,3,H,W]` 挤成 4D 甚至 3D，ResNet 直接报错。补丁改为 `reshape(B*N, C, H, W)`，**保留相机维度**。代价是权重按 6 相机训练，单前视属分布外输入，检测数与分数下降（实测 5.4 投影/帧 vs 6 路 8.4）。

3. **数据集/加载器**（`:247-257`）
   把 `cfg.data.test.ann_file` 指向 info pkl，`pop("map_ann_file")`（demo 不需要地图 GT）、`pop("samples_per_gpu")`，`test_mode=True`。`build_dataset` + `build_dataloader(samples_per_gpu=1, workers_per_gpu=0, shuffle=False)`。**关键点**：图像读图、0.5 缩放、归一化、pad 到 480×800、`Collect3D` 打包全部由官方 pipeline 完成；`lidar2img` 也在这里被同步缩放——自写 OpenCV 读图会丢这些元数据。

4. **构建模型**（`:259-261`）
   `cfg.model.pretrained = None`（主权重已含 backbone，且本机缺 resnet50 预训练文件）、`train_cfg = None`，然后 `build_model(cfg.model, test_cfg)`。

5. **加载权重**（`:262`）
   `load_checkpoint(model, args.checkpoint, map_location="cpu")` → 734 tensors 逐层匹配。

6. **上 GPU + eval**（`:263-264`）
   `MMDataParallel(model.cuda(), device_ids=[0])` → `model.eval()`。

**兼容性前置补丁**（`:68-78`）：模块导入时就把 `torch.inverse` 换成 CPU fallback——torch 1.9.1 的 cuSOLVER 在新驱动上对小矩阵求逆会崩，而 `inv(lidar2ego)` 正好是 4×4。若 >8 维则走原实现。这个补丁必须在任何求逆前生效。

**推理调用**（`:335-339`）：

```python
with torch.no_grad():
    for data in loader:
        result = model(return_loss=False, rescale=True, **data)
```

`return_loss=False` 切到推理分支；`rescale=True` 让 bbox 结果回到原图尺度。每帧耗时实测约 **0.249 s（4.0 fps）**；输出 mp4 的 `--fps 10` 只是播放速率，不等于推理帧率。

### 1.2 阶段二：把张量解析为有意义的检测结果

**输出契约**（`:340-344`）：

```python
pb = result[0]["pts_bbox"]
pts3d  = pb["pts_3d"]      # (N, 20, 2) float32，米制 (m0, m1)
scores = pb["scores_3d"]   # (N,) float32
labels = pb["labels_3d"]   # (N,) int64
keep = (scores > args.score_thresh).numpy()   # 默认 0.3
```

三层语义必须分清：

| 层 | 内容 | 由谁产生 |
| --- | --- | --- |
| head 原始输出 | `all_cls_scores (6,1,50,3)`、`all_pts_preds (6,1,50,20,2)`，归一化值 | `MapTRv2Head` |
| coder 解码 | `sigmoid → topk(50) → labels=idx%3 → denormalize_2d_pts → post_center_range` | `MapTRNMSFreeCoder.decode_single`（`nms_free_coder.py:223-291`） |
| demo 消费 | 三数组 + 0.3 阈值 + 轴变换 | 本脚本 |

**因此 `pts_3d` 已经是米制 `(m0,m1)`，不是 `[0,1]` 归一化值**——这一点决定了 C++ 侧补 coder 时必须把反归一化放在解析之前。

**类别语义表**（`:80-86`）：

| label | 名称 | 是否模型真实输出 | 颜色(BGR) |
| --- | --- | --- | --- |
| 0 | divider（车道分隔线） | 是 | 蓝 `(255,0,0)` |
| 1 | ped_crossing（人行横道） | 是 | 橙 `(0,165,255)` |
| 2 | boundary（道路边界） | 是 | 红 `(0,0,255)` |
| 3 | centerline（中心线） | **否**，仅 pkl GT 第 4 类，占位 | 青 `(255,255,0)` |

> 自由驾驶空间、导流线**不在**当前权重输出契约内。`CLASS_NAMES[3]` 是防御性占位；把新类别硬塞进 label 解析会静默落到这里，产生"看似正常、语义错误"的结果。

**位置/特征信息怎么来**：原生输出是 20 点**有序折线**（训练时等参数重采样，head 用差分做方向损失，点序不可打乱）。`center` 由 `mean(pts_world)` 派生，heading/length 由首末点派生，`code_size=2` 故 z 隐含为 0。曲线方程**不产出**，需要额外拟合（设计中的 `LaneCurveFitter`，未实现）。

### 1.3 阶段三：驱动 AR 可视化

**取标定矩阵**（`:346-351`）：

```python
meta = data["img_metas"][0].data[0][0]
l2i = np.asarray(meta["lidar2img"][cam])       # 已含 0.5 缩放
l2e = np.asarray(meta["lidar2ego"])
e2i = l2i @ np.linalg.inv(l2e)                 # 修正： ego-frame 点不能直接喂 lidar2img
```

这是历史上「线条悬在半空」的根因修复：`pts_3d` 的 z=0 是**ego 地面平面**，而 `lidar2img` 期望 LiDAR 系点（原点高 1.863 m）。不做 `inv(lidar2ego)` 会把整条线抬高 1.86 m。

**`project_and_draw()`**（`:268-299`）逐条折线做四件事：

1. 轴变换（`:279-280`）：`ex = p[:,1] (=m1)`、`ey = -p[:,0] (=-m0)`。这就是「旋转 90°」bug 的修复点。
2. 齐次化 + 投影（`:281-286`）：`ph = [ex, ey, 0, 1]` → `pr = e2i @ ph.T` → `u = pr[0]/z * sx`，`v = pr[1]/z * sy`。`sx = W/iw`、`sy = H/ih`（实测原图 1600×900 vs 网络输入 800×480 → 2.0 / 1.875）。
3. 双重掩码（`:285-288`）：`np.where(z==0, 1e-6, z)` 防除零；`z>0` 且 `0≤u<W`、`0≤v<H`；少于 2 个有效点丢弃。部分帧 `dets M < K` 是物理正确——前视只能看到前方。
4. 绘制（`:293-297`）：`cv2.polylines` + 可选 `cv2.putText` 类别与分数。

**底图来源**（`:321-366`）：默认读 pkl 的 `cams["CAM_FRONT"].data_path`；`--video-as-background` 时才用 `--input-video` 的帧（隐含 `--no-autogen`，帧数不符直接报错而非覆盖用户视频）。`--input-video` 默认只做帧数对齐校验——**它不是推理输入**。

**输出**（`:375-380`）：`cv2.VideoWriter(mp4v, fps)` 写 mp4，左上角叠加 `frame N | dets M/K`。全量 242 帧输出 `demo_ar.mp4` 42 MB，平均 6.9 投影/帧。

---

## 2. 嵌入式 C++ 侧：同样三件事怎么做

C++ 后处理位于 `cpp_postprocess/`，**638 行、6 个头文件 + 1 个 main**，依赖仅 Eigen3 + C++17，无 Python、无 GPU、无 mmcv。已在本机 `cmake -S . -B build && cmake --build build && ./build/maptr2_pp` 编译运行通过。

### 2.1 模型加载与推理

**当前状态：未实机**。部署手册 `§2.4`（`:242-262`）给出工程路径：新建 `deploy/orin_trt_infer.cpp`，加载 `.engine` → 反序列化 `ICudaEngine` → 创建 `IExecutionContext` → GPU buffer 异步推理 → 输出拷回 host。

三个硬约束（手册 `:15-23`）：

- 本机 RTX 4080 是 sm_89，Orin 是 sm_87，engine 不可互拷，必须在 Orin 本地构建；
- 本机未装 ONNX/onnxruntime/TensorRT/trtexec，导出命令是标准流程而非已验证；
- MapTRv2 官方无导出脚本，模型含 `CustomMSDeformableAttention` / `LSSTransform`，导出有真实风险。

**这意味着目前 C++ 侧能验证的是"后处理"，不是"端到端推理"**。伪代码（手册 `:248-254`）中的 `trt_infer(frame_imgs)` 尚未落地。

### 2.2 解析层：`ModelParser`（`parser.hpp:9-64`）

```cpp
Detection parseMapElement(const Eigen::MatrixX2f& pts_bev, int label,
                          float score, const EgoPose& pose) const {
  const double ego_x =  pts_bev(k, 1);   // forward <- m1
  const double ego_y = -pts_bev(k, 0);   // left    <- -m0
  const double wx = c*ego_x - s*ego_y + pose.x;
  const double wy = s*ego_x + c*ego_y + pose.y;
  ...
  d.center = d.pts_world.colwise().mean();
}
```

- **轴变换与 Python 完全一致**（`:31-32`），注释里明确标注了 2026-12-09 在 AR demo 的验证结论。
- `keep(score)`（`:59`）对应 Python 的 0.3 阈值。
- 多了 Python demo 不做的一步：**ego→world 旋转平移**（`:29-37`），yaw 来自 `EgoPose`，四元数顺序 `[w,x,y,z]` 已在 pkl 侧转换好。
- `Detection`（`types.hpp:28-35`）是跨模块契约：`{id, label, score, center(3), pts_world(K,2), timestamp}`。

### 2.3 静态地图后处理 + 动态目标跟踪

**静态链** `MapPostProcessor`（`map_post.hpp:9-84`）：对称 chamfer 距离（`:15-24`）、RDP 简化（`:27-38`/`:55-81`）、几何去重（`:41-52`）。对应 Python `maptr2_postprocess.py` 的 `_chamfer`/`_simplify`，算法一一对应。

**动态链** `Tracker`（`tracker.hpp:12-128`）+ `KalmanFilterCA`（`kalman.hpp:8-98`）+ `hungarian`（`association.hpp:20-85`）：

1. `predict`：CA 6D 状态 `[px,py,vx,vy,ax,ay]`，`F` 按 `p'=p+v·dt+0.5a·dt²` 构造，`Q` 用连续白噪声加速度标准块（`:34-45`）。
2. 代价矩阵：马氏距离平方 + 卡方门控（95%→5.99、99%→9.21），类别不一致直接给 `BIG=1e6`（`tracker.hpp:40-49`）。
3. 匈牙利最优一对一分配（`association.hpp:20-85`，JV 风格 O(n³)）。
4. `update`：卡尔曼增益 6×2，**Joseph form** 更新协方差 `P=(I−KH)P(I−KH)ᵀ+KRKᵀ`（`kalman.hpp:66-69`），数值稳定性优于朴素形式。
5. 轨迹生命周期：`Tentative → Confirmed`（连续 3 次命中）→ `Deleted`（超 `max_age`），未匹配检测分配新 ID（`tracker.hpp:91-101`）。
6. 输出 `TrackedObject`（`types.hpp:68-79`）：ID、位置/速度/加速度及其**标准差**（`sqrt(P(i,i))`，`tracker.hpp:116-118`）、置信度。

**这部分是 Python demo 完全没有的能力**——demo 是逐帧独立的（`queue_length=1`、`video_test_mode=False`），跨帧身份全靠后处理补。

### 2.4 AR 可视化在嵌入式侧怎么做

C++ 后处理**没有渲染层**，也不应强行加。部署手册 `§4`（`:346-403`）给出两条工程路径：

- **推荐：数据回传 + 开发机离线 AR**。Orin 回传 `meta.json`（必须含**已含 0.5 缩放的** `lidar2img`、`lidar2ego`、`img_shape`）+ `detections.json` + `frames/`，由 `ar_validate_offline.py` 复刻同一投影链出 mp4。优点：零端侧算力开销、可在开发机逐帧目视核对几何。
- 备选：端侧 overlay（OpenGL/GStreamer），实时但工作量大，标注为未实机。

---

## 3. 可复用部分（逐项对照）

| # | 资产/约定 | Python 位置 | C++ 位置 | 复用方式 |
| --- | --- | --- | --- | --- |
| 1 | 三数组契约 `pts_3d/scores_3d/labels_3d` | `:340-343` | `RawDetection`（`types.hpp:12-18`） | **直接映射**，字段名与形状写入接口文档 |
| 2 | 轴变换 `(m0,m1)→(m1,−m0)` | `:279-280` | `parser.hpp:31-32` | **逐字节对齐**，两侧已一致 |
| 3 | 阈值 0.3 | `:99/:344` | `parser.hpp:11/:59` | 配置化，不要硬编码在两处 |
| 4 | 类别编号 0/1/2 | `:80-86` | `types.hpp:13` | 共用枚举定义，含"3 不输出"说明 |
| 5 | ego→world 公式 | 部署手册 `:133` | `parser.hpp:33-35` | 公式相同，四元序 `[w,x,y,z]` 必须一致 |
| 6 | 点数 20 + 有序折线 | `:341` | `Eigen::MatrixX2f` K 行 | 保留点序，不做排序 |
| 7 | chamfer / RDP / 去重 | `maptr2_postprocess.py:44/53` | `map_post.hpp:15/27/41` | 算法同构，可直接对照移植 |
| 8 | 标定语义（K、`lidar2ego`、`can_bus`） | `:349-351` | `EgoPose` + 外部传入 | 语义复用，**矩阵值必须同帧** |

---

## 4. 工程化差异（不可直接复用）

| 维度 | Python demo | 嵌入式 C++ | 影响 |
| --- | --- | --- | --- |
| **模型入口** | mmcv `build_model` + `load_checkpoint`，动态图 | TRT engine 静态图 + 显式 buffer 管理 | 框架层完全重写；需在 Orin 本地构建 engine |
| **输入获取** | dataset 从 pkl 读图 + 标定，自动 0.5 缩放/归一化/pad | 外部喂图像与标定，预处理自行实现 | 最容易漏：缩放后 `lidar2img` 必须同步更新 |
| **coder 解码** | `MapTRNMSFreeCoder` 自动完成 | **需手写** topk(50)/`labels=idx%3`/反归一化/`post_center_range` | §5 详述 |
| **数据表示** | `torch.Tensor` + numpy 掩码 | `Eigen::MatrixX2f` + `float`/`std::vector` | 需一层显式转换，注意行主序/列主序 |
| **内存/生命周期** | `torch.no_grad()`，GC 管理 | 值语义 + `std::move`，预分配 buffer，无 GC | 实时系统要求确定性时延与内存 |
| **数值稳定** | `np.where(z==0,1e-6,z)` 防除零 | Joseph form 协方差 + 卡方门控 + `BIG=1e6` | C++ 侧更强调显式数值保护 |
| **可视化** | `cv2.polylines` 直接出 mp4 | 无渲染；回传离线 AR 或端侧 overlay | 验证路径不同，但投影公式可复用 |
| **时序** | 单帧独立，`prev_bev=None` | `Tracker` 维护跨帧 ID/KF/协方差 | C++ 承担了 demo 没有的时序职责 |
| **依赖体积** | conda 环境 6.9 GB + mmcv/mmdet3d | Eigen3 + C++17，二进制可拷 | 部署镜像差距三个数量级 |
| **调试方式** | 逐帧 dump JSON + 目视 mp4 | 自检程序 + 录包回传 | 端侧问题定位更依赖可观测性设计 |

---

## 5. 最大缺口：L0-b 的 coder 逻辑必须自己补

这是两端**唯一无法靠"照抄公式"解决**的差异，单独强调。

Python demo 里这一步是**隐式发生**的：

```
head 输出 (6,1,50,20,2) 归一化 [0,1]
   └─ MapTRNMSFreeCoder.decode_single
        ├─ sigmoid
        ├─ topk(50)
        ├─ labels = idx % 3
        ├─ denormalize_2d_pts: m0 = 30*x_n - 15, m1 = 60*y_n - 30
        └─ post_center_range 过滤
   └─ pts_3d (50,20,2) 米制   ← demo 从这里开始
```

若 C++ 侧直接把 TRT engine 输出当作 `pts_3d` 喂给 `parseMapElement`，**会把 `[0,1]` 当米用**，所有坐标挤在原点附近，后处理全盘失效，且不会报错——这是最危险的静默错误。

正确做法二选一：

- **方案 A（推荐）**：导出时把 coder 逻辑写进 ONNX 输出端（或包一层自定义 plugin），让 engine 直接吐米制 `pts_3d`，C++ 侧与 Python demo 契约完全一致。
- **方案 B**：C++ 补一个 `Decoder`，严格复刻上述五步，并用 `dump_frame0.json` 的 `pts_bev_first2` 做数值对齐（实测首条 divider score 0.943，首点 `(m0=12.394, m1=29.979)`）。

**状态**：方案 A/B 均未实机验证，手册 `§6` 已列为未完成项。

---

## 6. 已知不一致与边界

- **D-01（P1，待修）**：`maptr2_postprocess.py:117` 把 `(m0,m1)` 直接喂 `_ego_to_world`，缺 `(m1,−m0)` 轴变换；而 `dump_model_output.py`、`parser.hpp:31-32`、`maptr2_ar_demo.py:279-280` 都做了。单测 `test_ego_to_world` 测静态函数本身，不会暴露。文档给出修复片段，未擅自改动已验证脚本。
- **已验证**：本地 PyTorch 推理、张量 dump、AR 投影、Python/C++ 后处理编译运行、6 路/单前视自定义视频接入。
- **待实机**：ONNX 导出、TensorRT engine（Orin sm_87）、C++ engine 推理串联、`FreeSpaceBuilder`、端侧 overlay AR。
- **类别边界**：自由驾驶空间与导流线均不在模型输出契约内，需另做区域构造或重训，本文不伪称已实现。

---

## 附录：关键代码位置速查

| 环节 | 文件:行号 |
| --- | --- |
| 兼容性 patch（torch.inverse） | `maptr2_ar_demo.py:68-78` |
| 类别/颜色表 | `maptr2_ar_demo.py:80-86` |
| 单相机 squeeze 补丁 | `maptr2_ar_demo.py:192-224` |
| 模型/数据集/权重加载 | `maptr2_ar_demo.py:227-265` |
| 推理调用 | `maptr2_ar_demo.py:335-339` |
| 输出解析与阈值 | `maptr2_ar_demo.py:340-344` |
| 标定矩阵与 `ego2img` | `maptr2_ar_demo.py:346-351` |
| 轴变换 + 投影 + 绘制 | `maptr2_ar_demo.py:268-299` |
| coder 解码 | `nms_free_coder.py:223-291` |
| C++ 数据结构 | `cpp_postprocess/include/types.hpp:12-79` |
| C++ 解析 + 轴变换 + world | `cpp_postprocess/include/parser.hpp:21-43` |
| C++ chamfer/RDP/去重 | `cpp_postprocess/include/map_post.hpp:15-81` |
| C++ Kalman CA | `cpp_postprocess/include/kalman.hpp:8-98` |
| C++ 匈牙利 + 卡方门控 | `cpp_postprocess/include/association.hpp:20-89` |
| C++ tracker 生命周期 | `cpp_postprocess/include/tracker.hpp:19-127` |
| 部署推理路径（待实机） | `MapTRv2_部署操作手册.md:242-262` |
| Orin AR 回传验证 | `MapTRv2_部署操作手册.md:346-403` |
