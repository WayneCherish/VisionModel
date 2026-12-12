# MapTRv2 AR 可视化原理 与 后处理数据接口详解

> 目标：从**设计原理 / 技术选型 / 关键要点 / 避坑点**多个维度，把「模型输出解析 → 坐标转换 → 前视投影显示」这条链路讲到源码级；
> 并进一步说明**部署阶段如何把模型输出交给后处理**（重点是车道线、道路边界、自由驾驶空间）。
> 全部路径为绝对路径，命令为命令行级；运行环境写在第 0 章。
> 配套：`MapTRv2_部署操作手册.md`（部署链路）、`MapTRv2_自定义视频接入与推理配置.md`（自采视频）、`MapTRv2_脚本清单与验证操作顺序.md`（验证顺序）。

---

## 0. 运行环境与代码索引前置

| 项 | 值 |
|---|---|
| WSL 发行版 | `UniAD`（`wsl -d UniAD`） |
| conda 环境 | `MapTRv2`：Python 3.8.20 / torch 1.9.1+cu111 / mmcv-full 1.4.0 / numpy 1.24 / OpenCV |
| MapTR 仓库根 | `/home/wayne/maptr2_work/third_party/MapTR`（**推理必须从该目录运行**） |
| 工作根 | `/home/wayne/maptr2_work` |
| 权重 | `/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth` |
| config | `/home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py` |
| Windows 源目录 | `C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/` |

**环境自检**：

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python -c 'import torch,mmcv,cv2,numpy; print(torch.__version__, torch.cuda.is_available(), mmcv.__version__, cv2.__version__, numpy.__version__)' && ls -lh /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth"
```

**本文涉及的代码索引**（Windows 源 + WSL 运行副本）：

| 文件（WSL 绝对路径） | 职责 |
|---|---|
| `/home/wayne/maptr2_work/demo/maptr2_ar_demo.py` | AR 主脚本：逐帧推理 + 解析 + 坐标转换 + 投影绘制 + 视频输出 |
| `/home/wayne/maptr2_work/deploy/dump_model_output.py` | 输出解析探针：dump 一帧张量 → 阈值 → 轴变换 → ego→world，写 JSON |
| `/home/wayne/maptr2_work/deploy/ar_validate_offline.py` | Orin 回传数据离线 AR 验证（读 JSON 而非跑模型） |
| `/home/wayne/maptr2_work/maptr2_postprocess.py` | Python 后处理：阈值 / Chamfer 去重 / RDP 简化 / ego→world / EMA |
| `/home/wayne/maptr2_work/cpp_postprocess/include/parser.hpp` | C++ 解析层：`parseMapElement` 把 `(m0,m1)` 转 world |
| `/home/wayne/maptr2_work/cpp_postprocess/include/types.hpp` | 数据契约：`RawDetection` / `Detection` / `EgoPose` / `TrackedObject` |
| `.../third_party/MapTR/projects/mmdet3d_plugin/maptr/dense_heads/maptrv2_head.py` | 模型 head：`MapTRv2Head.get_bboxes`（行 895-921） |
| `.../third_party/MapTR/projects/mmdet3d_plugin/core/bbox/coders/nms_free_coder.py` | `MapTRNMSFreeCoder.decode_single`（行 223-291），决定 `pts_3d` 的物理含义 |
| `.../third_party/MapTR/projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py` | `get_data_info`（行 1239-1368），产出 `img_metas` 标定 |
| `.../third_party/MapTR/projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py` | `RandomScaleImageMultiViewImage`（行 348-379），0.5 缩放并更新 `lidar2img` |

> **一句话结论（先纠正一个常见误解）**：本权重 `num_classes=3`，只输出
> `divider`（车道分隔线）/ `ped_crossing`（人行横道）/ `boundary`（道路边界）。
> **「自由驾驶空间」「导流线」「车道中心线」当前都不是模型输出类别**，详见 §1.2。
> 部署时它们必须靠后处理派生或扩展模型类别，不能从 `labels_3d` 里直接读到。

---

## 1. 模型输出契约：到底在解析什么

### 1.1 从 head 到 `result` 的源码级链路

```
MapTRv2Head.forward  →  all_cls_scores / all_pts_preds (sigmoid, 归一化 [0,1])
        ↓  MapTRv2Head.get_bboxes (maptrv2_head.py:895-921)
        ↓  self.bbox_coder.decode(preds_dicts)
MapTRNMSFreeCoder.decode_single (nms_free_coder.py:223-291)
        ├─ cls_scores.sigmoid()                          # FocalLoss(use_sigmoid=True)
        ├─ scores, indexs = cls_scores.view(-1).topk(50) # max_num=50
        ├─ labels      = indexs % 3                      # num_classes=3
        ├─ bbox_index  = indexs // 3
        ├─ pts_preds   = pts_preds[bbox_index]
        ├─ final_pts_preds = denormalize_2d_pts(pts_preds, pc_range)
        │      x = x_norm * (15 - (-15)) + (-15) = x_norm*30 - 15   → m0 ∈ [-15, 15]
        │      y = y_norm * (30 - (-30)) + (-30) = y_norm*60 - 30   → m1 ∈ [-30, 30]
        └─ post_center_range 掩码过滤 → {bboxes, scores, labels, pts}
        ↓  detector.simple_test_pts / format results
result[0]["pts_bbox"] = {scores_3d, labels_3d, pts_3d}
```

**关键配置项（config 实测）**：

| 配置 | 值 | 影响 |
|---|---|---|
| `pts_bbox_head.type` | `MapTRv2Head` | 输出矢量折线而非 3D 框 |
| `num_classes` | **3** | `0=divider, 1=ped_crossing, 2=boundary` |
| `num_pts_per_vec` | **20** | 每条折线固定 20 点 |
| `bbox_coder.max_num` | **50** | `topk(50)` → raw 检测数 N=50 |
| `bbox_coder.pc_range` | `[-15,-30,-10,15,30,10]` | 反归一化的物理范围 |
| `bbox_coder.post_center_range` | `[-20,-35,-20,-35,20,35,20,35]` | 中心/框范围过滤 |
| `bbox_coder.score_threshold` | **未设置（None）** | coder 不做分数阈值，50 条全给出 |
| `code_size` | 2 | 折线点是 2D，z 隐含为 0 |
| `loss_cls` | `FocalLoss(use_sigmoid=True)` | 分类分用 sigmoid |
| `data.test.fixed_ptsnum_per_line` | 20 | 与 `num_pts_per_vec` 一致 |
| `queue_length` | 1 | 单帧推理，无时序 BEV 队列 |

**`result[0]["pts_bbox"]` 字段（所有下游的数据源头）**：

| 字段 | 形状 | dtype | 物理含义 |
|---|---|---|---|
| `pts_3d` | `(N, 20, 2)` | float32 | N 条地图元素，每条 **20 个有序折线点**，坐标 `(m0, m1)`，**米制、已反归一化** |
| `scores_3d` | `(N,)` | float32 | 置信度 0~1 |
| `labels_3d` | `(N,)` | int64 | 类别 id（0/1/2） |

实测：`num_raw: 50`，`scores > 0.3` 后 `num_kept: 10`（`outputs/dump_frame0.json`）。
`--score-thresh 0.3` 是**脚本/后处理侧阈值**，不是模型内置阈值——这一点在部署切 engine 时极易踩坑（见 §6.1）。

### 1.2 类别契约：哪些是模型输出，哪些不是 ⚠️

| 用户关心的元素 | 是否在 `labels_3d` | 实际来源 / 说明 |
|---|---|---|
| 车道线（车道分隔线） | ✅ `label=0` `divider` | 模型直接输出 20 点折线 |
| 道路边界 | ✅ `label=2` `boundary` | 模型直接输出 20 点折线 |
| 人行横道 | ✅ `label=1` `ped_crossing` | 模型直接输出 20 点折线（闭合/多边形语义由点序表达） |
| 车道中心线 `centerline` | ❌ | **GT 里有、模型不预测**：pkl 的 `annotation` 含 4 类（多一个 centerline），但 `num_classes=3`。`CLASS_NAMES` 第 4 项 `"centerline"` 只是防御性占位，避免越界 |
| 自由驾驶空间 / 可行驶区域 | ❌ | MapTRv2 是**矢量地图**模型，不输出区域分割或 occupancy。需由 boundary/divider 后处理派生（§6.3） |
| 导流线 / 导流区 | ❌ | nuScenes map expansion 无此层，MapTRv2 无此类别。近似物是 `divider` 中的短斜线段 |
| 停止线、路缘、箭头、信号灯 | ❌ | 不在 3 类契约内 |

> **工程含义**：把「自由驾驶空间」「导流线」写进 `labels_3d` 的解析代码，会得到静默错误（要么 label 越界、要么把 divider 误标成导流线）。
> 若下游必须要有这两类，路径只有三条：① 后处理几何派生；② 换/加一个输出这些类别的模型；③ 改 `map_classes` + `num_classes` + GT 生成后重训。详见 §6.3。

### 1.3 特征点信息的语义（不只是"一堆坐标"）

`pts_3d[i]` 是 `(20,2)` 的**有序折线**，不是无序点集：

1. **固定点数 20**：训练时由 `fixed_num_sampled_points` 对 GT 折线等参数间隔重采样得到；`num_pts_per_gt_vec` 与 `num_pts_per_vec` 不等时 head 内部用 `F.interpolate` 对齐（行 708-713）。
2. **点序有方向**：`maptrv2_head.py` 的 `denormed_pts_preds_dir` 用相邻点差分做方向损失（`dir_interval`），所以折线首尾顺序是有物理意义的。后处理的 RDP 简化、EMA 重采样、heading 计算都**依赖点序，不能打乱**。
3. **z 隐含为 0**：`code_size=2`，点都在 ego 地面平面。这是「贴地修正」存在的前提。
4. **可派生的"位置/特征点"信息**：
   - 中心点 `center = mean(pts_world)`（C++ `parser.hpp:38-41` 已实现）
   - 首末点、总长度、heading（首末点或 PCA）、局部曲率（二阶差分）
   - `dump_model_output.py` 已输出 `pts_bev_first2` / `pts_world_first2` 供数值核对

---

## 2. 设计原理

1. **为什么用 AR 而不是 BEV 鸟瞰图**：BEV 图能看全局，但难以暴露坐标系错误。把 BEV 矢量元素反投影回原始前视图像，能直接目视判断「线是否贴地」「是否沿车道纵向」「左右是否镜像」——三处坐标 bug 都是靠 AR 才定位出来的。代价是只能看到相机前方（`z>0`）。
2. **逐帧真实推理，不画 GT**：`maptr2_ar_demo.py` 每帧调 `model(return_loss=False, rescale=True, **data)`，用真实权重产出 `pts_bbox`；弃用的 `maptr2_demo_video.py` 只写左上角帧信息，属于假可视化。
3. **复用官方 dataset / pipeline，而不是手写读图**：`build_pipeline()` 用 `build_dataset(cfg.data.test)` + `build_dataloader(...)`，因此图像归一化、`RandomScaleImageMultiViewImage(0.5)`、`lidar2img` 缩放、`camera2ego`/`camera_intrinsics`/`can_bus` 全部与训练一致。自写 OpenCV 读图会丢掉这些元数据。
4. **两条坐标链分叉，共用一次轴变换**：
   ```
   pts_3d (m0,m1) ──(m1,-m0,0)──> ego (x前,y左,z上)
                                    ├─ 链 A：ego → image  → AR 显示（§4.2.2）
                                    └─ 链 B：ego → world  → 后处理/规控（§4.2.3）
   ```
   解析层只做一次 `(m1,-m0)`，之后两条链独立，避免重复变换引入符号错误。
5. **零拷贝/低依赖的可移植性**：解析与投影只用 `numpy` + `cv2`，不依赖 torch/mmcv 的推理结果对象，因此同一逻辑可直接移植到 C++/Orin（`ar_validate_offline.py` 就是纯 numpy/cv2 的离线版）。

---

## 3. 技术选型

| 选型 | 理由 | 代价 / 替代方案 |
|---|---|---|
| `MMDataParallel` + `build_dataloader` | 复用官方 pipeline，标定/归一化和训练一致 | 依赖完整 ML 栈；Orin 端要换成 TRT + C++ |
| `torch.inverse` → CPU monkeypatch | torch1.9 cuSOLVER 与 RTX4080 新驱动不兼容，4×4 求逆报 `cusparseCreate` | 仅本机开发需要；C++ 用 Eigen 无此问题 |
| `ego2img = lidar2img @ inv(lidar2ego)` | 复用 `img_metas` 里**已含 0.5 缩放**的投影矩阵 | 必须同时记录 `lidar2ego`，否则无法从 LiDAR 系换回 ego |
| `cv2.polylines` + `cv2.putText` | 轻量、无需 GUI、可批量生成视频 | 只有 2D 叠加，不做遮挡/深度排序 |
| `np.where(z==0, 1e-6, z)` | 除零保护，避免 NaN 扩散 | 配合 `z>0` 掩码才是正确过滤 |
| `valid.sum() < 2` 丢弃 | 少于 2 个有效点画不成折线 | 会漏掉"部分在视野内"的长线，属保守取舍 |
| `mp4v` + `cv2.VideoWriter` | 无需编码器依赖 | 有损压缩；抽帧目视足够，做像素级数值验证要用原图 |
| `--front-only` monkeypatch `extract_img_feat` | 官方 `img.squeeze_()` 把 `[1,1,3,H,W]` 挤成 3D；不修改仓库源码 | 单目是分布外输入，检测数下降 |
| 颜色用 **BGR** 常量 | OpenCV 原生通道序 | 用 RGB 会导致蓝红互换（常见低级错误） |
| 离线验证脚本读 JSON | 让 Orin 端只负责"记录"，不必移植投影代码到 C++ | 需要回传数据，不能实时 |

---

## 4. 关键要点：三阶段数据流（代码级）

### 4.1 阶段 A：解析（`maptr2_ar_demo.py:318-323`）

```python
result = model(return_loss=False, rescale=True, **data)
pb    = result[0]["pts_bbox"]
pts3d = pb["pts_3d"]       # (N,20,2) 米制 (m0,m1)
scores= pb["scores_3d"]    # (N,)
labels= pb["labels_3d"]    # (N,)  0/1/2
keep  = (scores > args.score_thresh).numpy()   # 布尔掩码，不打乱顺序
```

要点：用**布尔掩码**而非 `argsort` 重排，保证 `pts3d` / `scores` / `labels` 三个数组下标始终对齐；
后续 `np.where(keep)[0]` 逐条处理。类别只用于查颜色表，不参与几何。

`dump_model_output.py` 把同一阶段展开成可核对的 JSON：阈值 → 轴变换 → ego→world，
并写入 `axis_convention` 字符串，作为下游解析的契约说明。

### 4.2 阶段 B：坐标转换

#### 4.2.1 链 0：BEV `(m0,m1)` → ego（唯一且必须）

```python
ex = p[:, 1]     # forward  <- m1 ∈ [-30, 30]
ey = -p[:, 0]    # left     <- -m0，m0 正值指向自车右侧
ph = np.hstack([ex[:,None], ey[:,None], np.zeros((len(p),1)), np.ones((len(p),1))])
```

约定：ego = `(x 前, y 左, z 上)`；`point_cloud_range=[-15,-30,-10,15,30,10]`。
直接喂 `(m0,m1)` 会得到**横在路面上**的线（90° 旋转 bug）。

#### 4.2.2 链 A：ego → 前视图像（`maptr2_ar_demo.py:325-340`）

```python
meta = data["img_metas"][0].data[0][0]
l2i  = np.asarray(meta["lidar2img"][cam])     # 4x4，LiDAR → 缩放后图像
l2e  = np.asarray(meta["lidar2ego"])          # 4x4，LiDAR → ego
e2i  = l2i @ np.linalg.inv(l2e)               # ego(地面) → 图像
pr   = (e2i @ ph.T).T                          # (20,4) 齐次
z    = pr[:, 2]
u    = pr[:, 0] / np.where(z==0, 1e-6, z) * sx
v    = pr[:, 1] / np.where(z==0, 1e-6, z) * sy
```

**为什么要 `inv(lidar2ego)`**：`lidar2img` 的输入是 LiDAR 系点，其原点在车顶、比地面高约 **1.863 m**。
`pts_3d` 的 z=0 是 ego 地面系；直接投影会把整条线抬高 1.863 m，表现为"悬在半空"。

**`sx, sy` 从哪来**（`project_and_draw:260-263`）：
```python
H, W  = img.shape[:2]        # 原图，如 1600×900
ih, iw= img_shape[:2]        # pipeline 输出尺寸（0.5 缩放 + pad 后）
sx, sy= W/float(iw), H/float(ih)
```
`lidar2img` 已被 `scale_factor @ l2i` 更新到缩放后的像素系，因此投影结果必须乘回原图比例。
`img_shape` 由 `PadMultiViewImage` 写回（含 pad），这是线性缩放假设的误差来源。

**`img_metas` 关键字段与来源**：

| 字段 | 来源 | 用途 |
|---|---|---|
| `lidar2img[cam]` (4×4) | `nuscenes_offlinemap_dataset.py:1293-1310`，由 `cam_intrinsic` + `sensor2lidar_*` 组装，再被 `transform_3d.py:375` 左乘 scale_factor | 投影主矩阵 |
| `lidar2ego` (4×4) | `get_data_info:1277-1281`，由 `lidar2ego_translation/rotation` 组装 | 贴地修正 |
| `img_shape[cam]` | pipeline | `sx,sy` 缩放 |
| `camera2ego` / `camera_intrinsics` / `can_bus` | `get_data_info` / `CustomCollect3D` | 模型 encoder 的 MLP 输入 |
| `filename[cam]` | `img_filename` | 底图回退路径 |

#### 4.2.3 链 B：ego → world（后处理 / 规控，`dump_model_output.py:126-151`、`parser.hpp:21-43`）

```python
yaw = atan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))   # 四元数 [w,x,y,z]
c, s = cos(yaw), sin(yaw)
wx = c*ex - s*ey + tx
wy = s*ex + c*ey + ty
```
`tx,ty` 来自 `ego2global_translation`。C++ 版 `parseMapElement` 与之逐行对应，
并额外计算 `d.center = mean(pts_world)` 作为元素的"位置"。

### 4.3 阶段 C：投影显示（`project_and_draw:258-289`）

```python
valid = (z > 0) & (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
if valid.sum() < 2: continue
color = CLASS_COLORS[cls % 4]                  # BGR
poly  = np.stack([xs[valid], ys[valid]], 1).astype(np.int32)
cv2.polylines(canvas, [poly], False, color, args.line_width, cv2.LINE_AA)
if args.label:
    cv2.putText(canvas, "%s %.2f" % (name, score), tuple(poly[0]), ...)
```

| 类别 | BGR 颜色 | 视觉 |
|---|---|---|
| `0 divider` | `(255,0,0)` | 蓝 |
| `1 ped_crossing` | `(0,165,255)` | 橙黄 |
| `2 boundary` | `(0,0,255)` | 红 |
| `3 centerline`（占位，不出现） | `(255,255,0)` | 青 |

输出：左上角 `MapTRv2 AR | frame N | dets M/K`（M=成功投影数，K=超阈值检测数），
`cv2.VideoWriter(..., "mp4v", fps, (w,h))`。`M<K` 常是物理正确——后方元素 `z<0` 被过滤。

---

## 5. 避坑点（按维度归类，全部有实测/源码依据）

### 5.1 坐标系类

| # | 现象 | 根因 | 定位 / 修复 |
|---|---|---|---|
| 1 | 线条悬在半空 | `lidar2img` 期望 LiDAR 系（高 1.863 m），喂了 ego 地面点 | `ego2img = lidar2img @ inv(lidar2ego)` |
| 2 | 线条横在路面（90°） | `pts_3d` 是 `(m0,m1)` 而非 ego `(x,y)` | `ego=(m1,-m0)`；用 pkl GT 按同变换投影交叉验证 |
| 3 | 左右镜像 | 忘了 `m0+` 指向**右**，ego y 指向**左** | 必须取 `-m0`，不是 `+m0` |
| 4 | world 坐标整体旋转错 | 四元数当成 `[x,y,z,w]` | nuScenes/mmdet3d 是 `[w,x,y,z]`，yaw 公式见 §4.2.3 |
| 5 | 投影整体缩放偏 | `img_shape` 含 pad，`sx,sy` 是线性缩放假设 | 保持 1600×900 / 16:9；或按 `PadMultiViewImage` 结果重新推导 |

### 5.2 数值类

| # | 现象 | 根因 | 修复 |
|---|---|---|---|
| 6 | NaN 坐标 / 画布异常 | `z=0` 除零 | `np.where(z==0, 1e-6, z)` + `(z>0)` 双保护 |
| 7 | `dets 0/15` 误判为 bug | 检测在自车后方，前视看不到 | 物理正确；看后方用 7.1 的 6 相机 BEV |
| 8 | 点序被打乱后 RDP/EMA 全错 | 把 `(20,2)` 当无序点集排序 | 保留点序；Chamfer 可无序，RDP/EMA 不可 |
| 9 | 把 `[0,1]` 归一化坐标当米制 | 导出到 head 原始输出，未做 `denormalize_2d_pts` | `x=x_n*30-15`, `y=y_n*60-30`（§6.1） |

### 5.3 契约类

| # | 现象 | 根因 | 修复 |
|---|---|---|---|
| 10 | 以为有 centerline / 自由驾驶空间 / 导流线 | `CLASS_NAMES` 有 4 项、pkl GT 有 4 类，但 `num_classes=3` | 以 config `map_classes` 为准；见 §1.2 |
| 11 | 以为 0.3 是模型内置阈值 | coder `score_threshold=None`，阈值在脚本/后处理侧 | engine 侧要自己实现 topk + 阈值 |
| 12 | 以为 `pts_3d` 有 z | `code_size=2` | z 恒 0，贴地修正因此必要 |
| 13 | 颜色蓝红颠倒 | 用了 RGB 常量 | OpenCV 是 BGR |

### 5.4 工程类

| # | 现象 | 根因 | 修复 |
|---|---|---|---|
| 14 | `cusparseCreate(handle)` 报错 | torch1.9 cuSOLVER 与新驱动不兼容 | `torch.inverse` → CPU patch（脚本已内置） |
| 15 | 单前视 `Expected 4-dimensional input` | 官方 `img.squeeze_()` 假设多相机 | `--front-only` monkeypatch `extract_img_feat` |
| 16 | 自定义视频帧错位 / 被覆盖 | `--input-video` 帧数 ≠ pkl 帧数 | `--video-as-background`（隐含 `--no-autogen`） |
| 17 | 离线 AR 与在线结果不一致 | 回传的 `lidar2img` 未含 0.5 缩放 | 记录 pipeline 之后的 `lidar2img`（§6.5） |
| 18 | 多帧 `can_bus` 互相污染 | dataset in-place 修改 `can_bus` | 每帧独立数组副本 |

**诊断方法论**：三处坐标 bug 都是靠「2×2 对比图试 4 种轴映射 + 用 pkl GT 按同变换投影交叉验证」定位的；
数值链路则靠 `dump_model_output.py` 的 `pts_world_first2` 与 pkl `annotation` 比对。这比目视调参可靠。

---

## 6. 部署阶段：如何给后处理提供模型输出数据

### 6.1 先区分三种"模型输出"形态（最关键的接口判断）

| 形态 | 谁产出 | 坐标状态 | 后处理前必须补什么 |
|---|---|---|---|
| **L0-a PyTorch 高层结果** | `model(...)` → `result[0]["pts_bbox"]` | **已反归一化、米制 `(m0,m1)`、N=50、label 0/1/2** | 只需阈值 + 轴变换 + ego→world（`dump_model_output.py` / `parser.hpp` 现状） |
| **L0-b engine head 原始张量** | TRT engine 输出 `all_cls_scores` / `all_pts_preds` | **sigmoid 归一化 `[0,1]`**，数量为 `num_vec × num_classes × num_pts` | 必须 C++ 侧实现：`sigmoid` → `topk(50)` → `labels = idx % 3`、`bbox_idx = idx // 3` → `denormalize_2d_pts` → `post_center_range` 过滤 → 阈值 |
| **L1 解析后结构化** | `ModelParser.parseMapElement` | world 系 `(K,2)` + `center` | 交给 `map_post` / `tracker` |
| **L2 后处理输出** | `MapPostProcessor` / `tracker.step` | world 系简化折线 / 带 ID 状态估计 | 发布给规控 |

> 若按部署手册 §2.1 的「只导出出张量部分，后处理留在 C++」分层，Orin 拿到的是 **L0-b**。
> 此时**反归一化公式必须原样移植**：
> `m0 = x_norm * (pc_range[3]-pc_range[0]) + pc_range[0] = x_norm*30 - 15`，
> `m1 = y_norm * (pc_range[4]-pc_range[1]) + pc_range[1] = y_norm*60 - 30`。
> 漏掉这一步，后处理会把 `[0,1]` 当米，所有输出缩到车前一个像素量级。
>
> **推荐做法**：让 engine 的输出边界就停在 `MapTRNMSFreeCoder.decode` 之后（即直接输出 L0-a 的三张量），
> 把 `topk/反归一化/label 解码`放在 engine 外或随 engine 一起导出，避免 C++ 侧重复实现 coder 语义。

### 6.2 分层数据契约（L0 → L1 → L2）

**L0（每帧原始包，Orin → 后处理）**：

```
FrameRaw {
  uint64  timestamp_us;            // 采集时刻，不用接收时刻
  float32 pts_3d[N][20][2];        // (m0,m1) 米制
  float32 scores[N];
  int32   labels[N];               // 0 divider / 1 ped_crossing / 2 boundary
  EgoPose ego_pose {x, y, yaw, timestamp};
  float32 lidar2img[16];           // 4x4，含 pipeline 0.5 缩放（AR 验证用）
  float32 lidar2ego[16];           // 4x4
  int32   img_shape[2];            // [H, W]
}
```

**L1（解析后，`cpp_postprocess/include/types.hpp` 已定义）**：

```
Detection {
  int32 id = -1;  int32 label;  float32 score;
  Vector3f center;               // world 系 mean(pts_world)
  MatrixX2f pts_world;           // world 系折线，保留点序
  double timestamp;
}
```

**L2（后处理输出）**：
- 静态地图：`MapElement{label, points(world, RDP 简化后), score, track_id}`
- 动态目标：`TrackedObject{id, position, velocity, acceleration, std_pos/std_vel/std_acc, confidence}`，
  其中 `std_* = sqrt(diag(P))`（CA 6D Kalman，`kalman.hpp`）

### 6.3 按类别给数据：车道线 / 道路边界 / 自由驾驶空间

#### 6.3.1 车道线（divider）与道路边界（boundary）——直接给

二者都在 L0 契约内，按 `label` 分流即可，建议消息：

```
# MapElements.msg
std_msgs/Header header          # frame_id = map / odom
MapElement[] elements

# MapElement.msg
int32   id                     # track_id，稳定跨帧
int32   label                  # 0 divider / 1 ped_crossing / 2 boundary
float32 score
float64[2] center              # world 系中心点 = mean(points)
float64[] points_x             # world 系折线点（保留原始点序）
float64[] points_y
float32 heading                # 由首末点或 PCA 派生
float32 length                 # 折线累计长度
```

要点：
- **保留 20 点原始点序**，不要只发 RDP 简化后的点——规控做曲率/插值需要原始采样密度。
- `score` 不参与几何，只做可信度门控；`track_id` 由 `_associate`（Chamfer 关联 + EMA）产生，保证跨帧身份连续。
- 坐标一律 **world 系**，`header.frame_id` 明确写 `map`/`odom`，与规控约定一致（部署手册 §3.3）。

#### 6.3.2 自由驾驶空间（drivable area）——当前是缺口，必须派生

**现状**：`maptr2_postprocess.py`、`cpp_postprocess/include/map_post.hpp` 只做
阈值 / Chamfer 去重 / RDP 简化 / ego→world / EMA，**没有区域构造能力**。模型也不输出区域。

**可行派生方案（📐 设计，未实机实现）**：

| 方案 | 输入 | 输出 | 优缺点 |
|---|---|---|---|
| A. 边界配对成多边形 | `label=2 boundary` 左右两条折线 | world 系闭合 polygon | 最简单；依赖 boundary 完整、左右可配对 |
| B. 车道多边形 | boundary + `label=0 divider` | 多个 lane polygon | 能给出车道级可行驶区；需处理 divider 分叉/缺失 |
| C. BEV occupancy 栅格 | 所有 boundary/divider 栅格化 + 内部填充 | 占用栅格 | 规控最易用；需定义分辨率与 `pc_range` 对齐 |

`FreeSpaceBuilder` 建议流程：
```
1. 取 label==2 的 boundary，按 ego 纵向排序、按横向符号分左右组
2. 左右各拟合/重采样到相同点数，逐点配对生成条带
3. 首尾闭合 → polygon（world 系）
4. 可选：用 divider 把 polygon 切分成 lane polygon；或按 pc_range 栅格化为 occupancy
5. 输出 confidence = min(参与 boundary 的 score)，并附 source_ids 便于溯源
```

**接口建议**：
```
# DrivableArea.msg
std_msgs/Header header
geometry_msgs/Polygon boundary      # world 系可行驶区外轮廓
float32 confidence
int32[] source_element_ids         # 由哪些 boundary/divider 派生
uint8[] occupancy                  # 可选栅格，行主序
float32 resolution                 # 栅格分辨率，需与规控约定
int32   grid_width
int32   grid_height
```
置信度与溯源字段很重要：规控必须知道这块区域是"模型直接输出"还是"后处理派生"，以便设置安全裕度。
`bev_size=(200,100)` 与 `pc_range=[-15,-30,-10,15,30,10]` 可作为栅格尺寸设计的参考，但**分辨率必须与规控团队显式约定**。

#### 6.3.3 导流线——不是类别，需要扩展

| 路径 | 做法 | 代价 |
|---|---|---|
| 后处理规则 | 从 `divider` 中按几何规则筛短、斜、位于路口的折线 | 无需重训，但召回/精度不可控 |
| 加类别重训 | 改 `map_classes` / `num_classes` / GT 生成（nuScenes 无现成 GT） | 需要标注数据 |
| 换模型 | 接一个输出 `drivable_area` / `lane` / 交通标线的分割或矢量模型 | 多模型推理，Orin 算力预算上升 |

> 现状下若把导流线当 `label=3` 解析，会静默落到 `CLASS_NAMES[3]="centerline"` 上，产生**看似正常但语义错误**的结果——这是最危险的坑。

### 6.4 传输通道与时序约束

| 通道 | 适用 | 实现 |
|---|---|---|
| ROS2 topic（推荐） | Autoware / Cartographer | `/perception/map_elements`、`/perception/drivable_area`、`/perception/objects` |
| UDP / ZMQ | 规控是独立非 ROS 进程 | 结构化二进制 / JSON 组包 |
| 共享内存 | 同机紧耦合 | 环形缓冲 + 无锁队列 |

约束（部署手册 §3.3）：
1. 时间戳用 `ego_pose.timestamp`（采集时刻），不要用接收时刻；
2. 全部 world 系 + 明确 `frame_id`；
3. 推理占端到端延迟大头，后处理微秒级，规控通常要求 <100 ms，需 Orin 实测；
4. **某帧检测为空也要发布空数组**，让规控区分"没看到"与"通信断了"。

### 6.5 Orin 回传用于 AR 验证的记录格式

`deploy/ar_validate_offline.py` 要求的目录（**离线 AR 不跑模型，只读记录**）：

```
/home/wayne/maptr2_work/records/orin_run1/
  frames/000000.jpg                 # 至少 CAM_FRONT 原图
  meta.json                         # 每帧一个 dict
  detections.json                   # 每帧 {pts_3d, scores, labels, tracked}
```

`meta.json` 每帧必须含：`ego2global_translation[3]`、`ego2global_rotation[4]`、
`lidar2ego_translation[3]`、`lidar2ego_rotation[4]`、**`lidar2img`(4×4)**、`img_shape[H,W]`。
其中 `lidar2img` 必须是 **pipeline 0.5 缩放之后**的矩阵，否则 `sx,sy` 与投影不匹配。

脚本 `build_projection()` 用 `l2i @ inv(l2e)` 重建 `ego2img`，再用同样的 `(m1,-m0)` 轴变换投影，
本质是 §4.2 的纯 numpy 复刻（`ar_validate_offline.py:49-70, 94-121`）。

**【WSL-A】离线 AR 命令**：

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/deploy/ar_validate_offline.py --record-dir /home/wayne/maptr2_work/records/orin_run1 --out /home/wayne/maptr2_work/outputs/demo_ar_orin.mp4 --score-thresh 0.3 --fps 10 --label"
```

### 6.6 端到端数值自检

**【WSL-A】**（同帧对比基准）：

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/third_party/MapTR && export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR && python /home/wayne/maptr2_work/deploy/dump_model_output.py --config /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py --checkpoint /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl --out /home/wayne/maptr2_work/outputs/dump_frame0.json --frame 0 --score-thresh 0.3"
```

| 判据 | 方法 |
|---|---|
| engine 与 PyTorch 数值对齐 | 同帧 `pts_3d` 逐元素比对（先确认是否都做过反归一化） |
| 解析正确 | `pts_world_first2` 与 pkl `annotation` 同系数值接近 |
| 后处理不引入偏移 | C++ `center` 投影 vs 原始折线投影一致 |
| AR 几何正确 | 抽帧：线贴地、沿车道纵向、无横置、无悬空 |
| ID 连续 | 回传序列同一元素 `track_id` 不跳变 |

---

## 7. 状态汇总（不包装成已完成）

| 环节 | 状态 | 依据 |
|---|---|---|
| PyTorch 推理 → 解析 → 坐标转换 → AR 投影 | ✅ 本机已验证 | 242 帧 60.3 s / avg 6.9 投影每帧；`demo_ar.mp4` 42 MB |
| 输出张量 dump 与 ego→world 数值核对 | ✅ 本机已验证 | `outputs/dump_frame0.json`，`num_raw:50` |
| Python 后处理 / C++ 解析层 | ✅ 本机已验证 | 单测 `5 passed`；C++ `./build/maptr2_pp` 4 段演示 |
| Orin 回传离线 AR 脚本 | 🧪 语法通过，待回传数据 | `ar_validate_offline.py` |
| ONNX / TensorRT / Orin 实机 | 🧪 待实机 | 本机 sm_89、无 onnx/trtexec；Orin sm_87 |
| L0-b（engine head 输出）的 C++ 侧 topk/反归一化 | 📐 设计完成，未实机实现 | §6.1 |
| `FreeSpaceBuilder` / `DrivableArea.msg` | 📐 设计建议，未实机实现 | §6.3.2 |
| 导流线类别扩展 | 📐 需重训或换模型，未实现 | §6.3.3 |

---

## 8. 交付文件清单

| 文件 | 位置 | 作用 |
|---|---|---|
| 本文 | 工作区根 + WSL `docs/` | AR 原理、坐标链、避坑、后处理数据接口契约 |
| `maptr2_ar_demo.py` | 工作区根 + `/home/wayne/maptr2_work/demo/` | AR 主实现（解析/转换/投影） |
| `dump_model_output.py` | `deploy/`（Win + WSL） | 输出解析与数值自检基准 |
| `ar_validate_offline.py` | `deploy/`（Win + WSL） | Orin 回传离线 AR |
| `maptr2_postprocess.py` / `cpp_postprocess/` | 工作区根 + WSL | L1/L2 后处理参考实现 |
| `MapTRv2_部署操作手册.md` | 工作区根 + WSL `docs/` | 四阶段部署链路、规控消息定义 |
