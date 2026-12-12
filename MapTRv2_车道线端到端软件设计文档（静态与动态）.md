# MapTRv2 车道线端到端软件设计文档（静态设计 + 动态设计）

> **范围**：以「车道线 / 车道分隔线 `divider`（`label=0`）」为例，追踪从**原始图像输入**到**点列 `point list`（并可派生为曲线方程）**的完整穿越链路：
> 每个模块的输入 / 输出、数据流与张量形状、权重 / 模型 / config / 脚本、可视化分支、时序与状态、耗时、验证命令。
> **全部路径为绝对路径**；命令为命令行级；运行环境写在第 0 章。
>
> 配套文档：`MapTRv2_操作手册.md`（部署与 7.x 验证）、`MapTRv2_部署操作手册.md`（Orin 链路）、
> `MapTRv2_AR可视化原理与后处理数据接口详解.md`（坐标链与后处理契约）、
> `MapTRv2_数据集制作与AR可视化流程.md`、`MapTRv2_自定义视频接入与推理配置.md`、
> `MapTRv2_脚本清单与验证操作顺序.md`。

---

## 0. 运行环境前置

| 项 | 值 |
|---|---|
| WSL 发行版 | `UniAD`（`wsl -d UniAD`） |
| conda 环境 | `MapTRv2`：Python 3.8.20 / torch 1.9.1+cu111 / mmcv-full 1.4.0 / mmdet 2.14 / mmdet3d 0.17.2 / numpy 1.24 / OpenCV / Eigen3 |
| GPU | RTX 4080 (sm_89)；训练权重来自 8× RTX 3090 |
| 仓库根（**必须作为 cwd**） | `/home/wayne/maptr2_work/third_party/MapTR` |
| 工作根 | `/home/wayne/maptr2_work` |
| Windows 源目录 | `C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/` |
| `PYTHONPATH` | `/home/wayne/maptr2_work/third_party/MapTR` |

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python -c 'import torch,mmcv,cv2,numpy; print(torch.__version__, torch.cuda.is_available(), mmcv.__version__, cv2.__version__, numpy.__version__)' && ls -lh /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth"
```

> **为什么 cwd 必须是仓库根**：`cfg.data.test.data_root = data/nuscenes/`，mini pkl 里
> `cams[*].data_path = ./data/nuscenes/samples/CAM_FRONT/xxx.jpg` 也是相对路径。
> 换目录 → `LoadMultiViewImageFromFiles` 读图失败。这是静态设计里最容易被忽视的隐式依赖。

**主执行命令（E1，6 相机 mini → AR 前视投影）**：

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/third_party/MapTR && export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR && python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 --out /home/wayne/maptr2_work/outputs/demo_ar.mp4 --score-thresh 0.3 --fps 10 --label"
```

---

## 1. 静态设计

### 1.1 系统分层与模块清单

按「数据 → 特征 → BEV → 矢量解码 → 消费」分层，共 14 个模块（M01~M14）：

| ID | 层 | 模块 / 类 | 文件（绝对路径） | 职责 |
|---|---|---|---|---|
| M01 | 数据 | `info pkl` 数据契约 | `/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl` | 242 帧，逐帧 6 相机 `data_path` + 标定 + ego pose |
| M02 | 数据 | `NuScenesOfflineMapDataset.get_data_info` | `/home/wayne/maptr2_work/third_party/MapTR/projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py:1239-1369` | 把 pkl 帧转成 `input_dict`，组装 `lidar2img` / `camera2ego` / `camera_intrinsics` / `can_bus` |
| M03 | 数据 | `CustomLoadMultiViewImageFromFiles` | `.../datasets/pipelines/loading.py:21-86` | 按 `img_filename` 逐相机 `mmcv.imread`，产出 `results['img']` |
| M04 | 数据 | `RandomScaleImageMultiViewImage` | `.../datasets/pipelines/transform_3d.py:348-382` | 0.5 缩放 + `scale_factor @ lidar2img` 同步更新投影矩阵 |
| M05 | 数据 | `NormalizeMultiviewImage` / `PadMultiViewImage` / `DefaultFormatBundle3D` / `CustomCollect3D` | `.../pipelines/transform_3d.py:258-344`（Collect3D） | 归一化 / pad 到 32 倍数 / 打包 `DataContainer` / 收集 `img_metas` |
| M06 | 数据 | `build_dataloader` | `.../datasets/builder.py` | `samples_per_gpu=1, workers_per_gpu=0, shuffle=False`，产出 `data` batch |
| M07 | 模型 | `MapTRv2.forward_test` / `simple_test` | `.../maptr/detectors/maptrv2.py:322-410` | 测试入口、场景切换、`prev_bev`/`can_bus` 状态维护 |
| M08 | 模型 | `ResNet50` + `FPN` | `mmdet/mmdet3d` 构建；权重在 `.pth` 内 | 6 视图提特征 → 单尺度 256 通道 |
| M09 | 模型 | `MapTRPerceptionTransformer` + `LSSTransform` | `.../maptr/modules/transformer.py:35-411`、`encoder.py:1044-1173` | LSS 视图变换 → `bev_embed` + `depth`（含 `DepthNet`、`can_bus_mlp`） |
| M10 | 模型 | `MapTRv2Head.forward` / `get_bboxes` | `.../maptr/dense_heads/maptrv2_head.py:279-445, 895-921` | 6 层 decoder + cls/reg 分支 → `all_cls_scores` / `all_pts_preds` |
| M11 | 模型 | `MapTRNMSFreeCoder.decode_single` | `.../core/bbox/coders/nms_free_coder.py:223-291` | sigmoid → topk(50) → label 解码 → 反归一化 → 范围过滤 |
| M12 | 消费 | `MapTRv2.pred2result` | `.../detectors/maptrv2.py:357-384` | 转 CPU tensor，`result[0]["pts_bbox"]` 四个字段 |
| M13 | 消费 | `maptr2_ar_demo.py`（解析 + 投影 + 绘制） | `/home/wayne/maptr2_work/demo/maptr2_ar_demo.py:268-395` | 阈值 → `(m1,-m0)` → `ego2img` → `cv2.polylines` → mp4 |
| M14 | 消费 | 后处理 / 部署探针 | `demo/maptr2_postprocess.py`、`deploy/dump_model_output.py`、`deploy/ar_validate_offline.py`、`cpp_postprocess/` | point list → world 折线 / JSON / 离线 AR / C++ 结构体 |

**旁路模块（可视化与验证）**：`scripts/runpy_vis_with_inverse_patch.py`（7.1 官方 BEV 可视化）、
`deploy/export_onnx.py`（🧪 设计）、`tests/maptr2_unit_test.py`（后处理单测）、
`scripts/build_custom_video_infos.py`（自采视频接入）。

### 1.2 资产清单（权重 / 模型 / 配置 / 脚本 / 产物）

| 类别 | 绝对路径 | 实测 / 说明 |
|---|---|---|
| **主权重** | `/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth` | **484,938,157 B**，顶层 `['meta','state_dict','optimizer']`，`state_dict` **734 tensors** |
| 权重分布 | 同上 | `img_backbone` 318、`img_neck` 4、`pts_bbox_head` 412；`pts_bbox_head` 内 encoder 125 / decoder 168 / cls_branches 6×10 / reg_branches 6×6 / instance_embedding 1 / pts_embedding 1 |
| 权重 `meta` | 同上 | `epoch=24, iter=21120`，`exp_name=maptrv2_nusc_r50_24ep.py`，`mmdet 2.19.0 / mmdet3d 0.17.2 / mmcv 1.4.0 / mmseg 0.19.0`，`time=Sat Sep 2 13:14:13 2023`，`best_score=0.6106548 (best_NuscMap_chamfer/mAP_epoch_22)` |
| 预训练占位 | `model.pretrained.img = ckpts/resnet50-19c8e357.pth` | **本机 MISSING**，但 `build_pipeline` 显式 `cfg.model.pretrained=None` 且主权重已含 backbone → 无需该文件 |
| **config** | `/home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py` | 见 §1.3 |
| **数据 pkl** | `/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl` | 2,590,445 B；`{"infos": 242 帧, "metadata": {"version":"v1.0-trainval"}}` |
| config 默认 ann | `data/nuscenes/nuscenes_map_infos_temporal_val.pkl` / `nuscenes_map_anns_val.json` | 相对路径；本机 **MISSING**，只影响官方 AP/chamfer 评估；AR 脚本把 `ann_file` 替换为 `--info-pkl` 并 `pop("map_ann_file")` |
| 图像帧 | `./data/nuscenes/samples/CAM_*/<name>.jpg`（相对 cwd 解析） | 6 相机 × 242 帧 |
| 输入视频 | `/home/wayne/maptr2_work/inputs/cam_front_mini.mp4` | 38,260,557 B，242 帧（与 pkl 严格对齐），仅作**底图 / 帧数校验**，不是推理输入 |
| **核心脚本** | `/home/wayne/maptr2_work/demo/maptr2_ar_demo.py` | 主交付：逐帧真实推理 + AR |
| 解析探针 | `/home/wayne/maptr2_work/deploy/dump_model_output.py` | 单帧张量 dump → JSON（含 `pts_world_first2`） |
| 离线 AR | `/home/wayne/maptr2_work/deploy/ar_validate_offline.py` | 读 `meta.json` + `detections.json` 复刻投影链 |
| Python 后处理 | `/home/wayne/maptr2_work/demo/maptr2_postprocess.py` | 阈值 / Chamfer 去重 / RDP / ego→world / EMA / track_id |
| C++ 后处理 | `/home/wayne/maptr2_work/cpp_postprocess/{CMakeLists.txt,include/*.hpp,src/main.cpp}` | Eigen3 + C++17，`./build/maptr2_pp` |
| 单测 | `/home/wayne/maptr2_work/tests/maptr2_unit_test.py` | 独立 runner，`5 passed, 0 failed` |
| **产物** | `/home/wayne/maptr2_work/outputs/demo_ar.mp4` | 43,509,280 B，242 帧 @10 fps，avg 6.9 投影/帧 |
| 产物 | `/home/wayne/maptr2_work/outputs/dump_frame0.json` | 5,789 B，`num_raw=50 / num_kept=10` |
| 产物 | `/home/wayne/maptr2_work/outputs/demo_mini.mp4` | 7.1 官方 BEV 可视化（非本链路输出） |

### 1.3 模型结构静态视图（config 实测）

| 组件 | 关键配置 | 值 |
|---|---|---|
| `model.type` | 检测器 | `MapTRv2`（继承 `MVXTwoStageDetector`） |
| `img_backbone` | ResNet50 | `depth=50, num_stages=4, out_indices=(3,), frozen_stages=1, norm_cfg=BN(requires_grad=False), norm_eval=True` |
| `img_neck` | FPN | `in_channels=[2048], out_channels=256, num_outs=1, start_level=0, add_extra_convs='on_output'` |
| `transformer` | `MapTRPerceptionTransformer` | `embed_dims=256, num_cams=6, use_can_bus=True`，含 `can_bus_mlp`、`level_embeds`、`cams_embeds`、`reference_points` |
| `encoder` | **`LSSTransform`** | `in/out=256, downsample=2, dbound=[1.0,35.0,0.5], grid_config.x=[-30,-30,0.15], y=[-15,-15,0.15], z=[-10,10,20], depth=[1,35,0.5], loss_depth_weight=3.0, depthnet_cfg.aspp_mid_channels=96` |
| `decoder` | `MapTRDecoder` | `num_layers=6, return_intermediate=True`，`DecoupledDetrTransformerDecoderLayer`，`num_vec=50, num_pts_per_vec=20`，attn 含 `CustomMSDeformableAttention` |
| `pts_bbox_head` | `MapTRv2Head` | `num_classes=3, code_size=2, bev_h=200, bev_w=100, num_query=900` |
| query 配置 | — | `num_vec_one2one=50, num_vec_one2many=300, k_one2many=6, num_pts_per_vec=20, num_pts_per_gt_vec=20, query_embed_type='instance_pts', transform_method='minmax', as_two_stage=False, with_box_refine=True` |
| 辅助分割 | `aux_seg` | `use_aux_seg=True, bev_seg=True, pv_seg=True, seg_classes=1, feat_down_sample=32`（仅训练用监督，不进 `result`） |
| 损失 | — | `FocalLoss(use_sigmoid=True)`, `PtsL1Loss(5.0)`, `PtsDirCosLoss(0.005)`, `SimpleLoss`×2 |
| `bbox_coder` | `MapTRNMSFreeCoder` | `max_num=50, num_classes=3, pc_range=[-15,-30,-10,15,30,10], post_center_range=[-20,-35,-20,-35,20,35,20,35], voxel_size=[0.15,0.15,20], score_threshold=None` |
| 全局 | — | `queue_length=1, bev_h_=200, bev_w_=100, use_grid_mask=True, video_test_mode=False, test_cfg=None` |

**类别契约**：`0=divider`（车道分隔线，即本文的"车道线"）、`1=ped_crossing`（人行横道）、`2=boundary`（道路边界）。
`centerline` / 自由驾驶空间 / 导流线**不是模型输出类别**（详见 `MapTRv2_AR可视化原理与后处理数据接口详解.md` §1.2）。

### 1.4 数据契约（每一层的输入 / 输出）

#### 1.4.1 M01 `info pkl` 单帧

| 字段 | 类型 / 形状 | 首帧实测 |
|---|---|---|
| `token` / `scene_token` / `prev` / `next` | str | `ca9a282c9e77460f8360f564131a8af5` / `cc8c0bf57f984915a77078b10eb33198` |
| `timestamp` | int (µs) | `1532402927647951` |
| `ego2global_translation` | (3,) | `[411.3039, 1180.8904, 0.0]` |
| `ego2global_rotation` | (4,) `[w,x,y,z]` | `[0.5720, -0.0017, 0.0118, -0.8201]` → yaw `-1.9236 rad` |
| `lidar2ego_translation` | (3,) | `[0.943713, 0.0, 1.84023]`（**地面 z 抬升来源**） |
| `can_bus` | (18,) | 前 3 位 = ego 平移，3:7 = 四元数，[-2] = 航向角(rad)，[-1] = 航向角(deg) |
| `cams` | dict，**顺序固定** | `CAM_FRONT, CAM_FRONT_RIGHT, CAM_FRONT_LEFT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT` |
| `cams[k].data_path` | str（相对 cwd） | `./data/nuscenes/samples/CAM_FRONT/n015-...__CAM_FRONT__1532402927612460.jpg` |
| `cams[k].cam_intrinsic` | (3,3) | `fx=fy=1266.4172, cx=816.2670, cy=491.5071` |
| `cams[k].sensor2ego_rotation/translation` | (4,)/(3,) | CAM_FRONT 平移 `[1.7008, 0.0159, 1.5110]` |
| `cams[k].sensor2lidar_*` / `ego2global_*` | 矩阵 / 数组 | 组装 `lidar2img` / `camego2global` 用 |
| `annotation` | dict（4 类 GT） | `divider / ped_crossing / boundary / centerline`，**demo 不用** |
| `sweeps` / `lidar_path` / `map_location` / `frame_idx` | — | 占位/训练用 |

#### 1.4.2 M02 `input_dict`（→ pipeline `results`）

`get_data_info:1260-1343` 产出：`sample_idx, pts_filename, lidar_path, sweeps, ego2global_*, lidar2ego_*, prev_idx, next_idx, scene_token, can_bus, frame_idx, timestamp, map_location, lidar2ego(4×4), img_filename[6], lidar2img[6](4×4), cam_intrinsic[6](3×3), lidar2cam[6](4×4), camera2ego[6](4×4), camera_intrinsics[6](4×4), camego2global[6](4×4), ann_info, lidar2global(4×4)`。

关键组装（`nuscenes_offlinemap_dataset.py:1293-1310`）：

```python
lidar2cam_r  = inv(sensor2lidar_rotation)
lidar2cam_t  = sensor2lidar_translation @ lidar2cam_r.T
viewpad      = eye(4); viewpad[:3,:3] = cam_intrinsic
lidar2img_rt = viewpad @ lidar2cam_rt_t          # 4x4，LiDAR → 原始像素
```

⚠️ `get_data_info:1351-1358` **in-place 覆写 `can_bus`**（`can_bus[:3]=translation`、`[3:7]=rotation`、`[-2]/[-1]=patch_angle`），
因为 `info = self.data_infos[index]` 是 pkl 里的同一对象 → 多帧读取会互相污染；这是设计上的隐式状态，见 §2.7。

#### 1.4.3 M05 / M06 `data` batch（模型入口）

| key | 形状 / 类型 | 说明 |
|---|---|---|
| `img` | `list[DataContainer]` → `[1, 6, 3, 480, 800]` | `CustomCollect3D` 打包；**实测** `img_shape=(480,800,3)`、`ori_shape=(450,800,3)`、`pad_shape=(480,800,3)`（0.5 缩放后 450 向上 pad 到 32 倍数 480，800 本身是 32 倍数） |
| `img_metas` | `DataContainer(cpu_only=True)`，`data[0][0]` 才是 dict | `filename[6], ori_shape[6], img_shape[6], lidar2img[6](4×4), camera2ego, camera_intrinsics, can_bus, ego2global_*, lidar2ego, ...` |
| 归一化 | `mean=[123.675,116.28,103.53]`, `std=[58.395,57.12,57.375]`, `to_rgb=True` | 与训练一致 |

`CustomCollect3D` 默认 `meta_keys=('filename','ori_shape','img_shape','lidar2img', ...)`（`transform_3d.py:303-336`）。
**`lidar2img` 是 pipeline 之后（含 0.5 缩放）的矩阵**——实测 `lidar2img[0][0][0]=631.744`
（并非简单的 `fx/2=633.209`，因为还含 `lidar2cam` 旋转项），所以不能由原始 `cam_intrinsic` 自行重算，
必须与 `img_shape` 一起从 `img_metas` 回传，这是 AR 与 Orin 离线验证对齐的前提。
由 `img_shape=(480,800)` 得 **`sx = 1600/800 = 2.0`、`sy = 900/480 = 1.875`**。

#### 1.4.4 M10 head 输出 `preds_dicts`（L0-b 形态）

| 字段 | 形状 | 说明 |
|---|---|---|
| `all_cls_scores` | `(6, B, 50, 3)` | 6 个 decoder 层，one2one 分支，50 个 vec × 3 类 |
| `all_pts_preds` | `(6, B, 50, 20, 2)` | 归一化 `[0,1]` 折线点 |
| `all_bbox_preds` | `(6, B, 50, 4)` | `transform_box(minmax)` 由点集求 `cx,cy,w,h` |
| `bev_embed` | `(B, 200×100, 256)` | BEV 特征 |
| `depth` / `seg` / `pv_seg` | — | 训练期深度/分割监督，推理时仍在 dict 内但不进 `result` |
| `*_one2many` | 300 vec 分支 | 仅训练 loss 使用，`forward` 中 test 时 `num_vec = num_vec_one2one = 50` |

#### 1.4.5 M12 最终接口 `result[0]["pts_bbox"]`（L0-a 形态）

| 字段 | 形状 | dtype | 含义 |
|---|---|---|---|
| `pts_3d` | `(50, 20, 2)` | float32 (CPU) | 米制、已反归一化的 `(m0 横向±15m[+=右], m1 纵向±30m[+=前])`，**20 点有序折线** |
| `scores_3d` | `(50,)` | float32 | sigmoid 置信度 |
| `labels_3d` | `(50,)` | int64 | 0/1/2 |
| `boxes_3d` | `(50, 4)` | — | 由点集 minmax 派生的框，只用于 `post_center_range` 过滤 |

### 1.5 常量与约定（静态配置项）

| 项 | 值 |
|---|---|
| 坐标系 | `ego = (x 前, y 左, z 上)`；`point_cloud_range=[-15,-30,-10,15,30,10]`；四元数 `[w,x,y,z]` |
| 轴变换 | `ego=(m1, -m0, 0)`（唯一且必须） |
| 反归一化 | `m0 = x_n*30 - 15`，`m1 = y_n*60 - 30` |
| 阈值 | `--score-thresh 0.3`（**脚本/后处理侧**，coder 内 `None`） |
| AR 颜色（BGR） | `divider(255,0,0)` 蓝 / `ped_crossing(0,165,255)` 橙 / `boundary(0,0,255)` 红 |
| 视频 | `mp4v` @ `--fps 10`（播放速率，非推理速率） |
| 6 相机顺序 | `CAM_FRONT → FRONT_RIGHT → FRONT_LEFT → BACK → BACK_LEFT → BACK_RIGHT` |

---

## 2. 动态设计

### 2.1 端到端时序（一帧内的调用序列）

```
[驱动] maptr2_ar_demo.main()  ── for data in loader (242 次) ─────────────────┐
  │                                                                        │
  ├─ M06 build_dataloader → M02 get_data_info → M03 读 6 张 jpg             │
  │    → M04 0.5 缩放(含 lidar2img 更新) → M05 归一化/pad/Collect3D          │
  │                                                                        │
  ├─ M07 model(return_loss=False, rescale=True, **data)                     │
  │    forward_test → (video_test_mode=False ⇒ prev_bev=None, can_bus 清零)   │
  │    → simple_test → extract_feat → extract_img_feat                      │
  │       [M08] img.squeeze_(): [1,6,3,H,W]→[6,3,H,W] → grid_mask           │
  │              → ResNet50 → FPN → view(B,6,256,h,w)                       │
  │    → simple_test_pts                                                    │
  │       [M09] LSSTransform: DepthNet(含 can_bus/camera_intrinsics MLP)     │
  │              → 视锥 frustum → voxel pooling → bev_embed + depth          │
  │       [M10] MapTRPerceptionTransformer: 6 层 MapTRDecoder               │
  │              → hs(6,B,1000,256) → 6× cls/reg 分支                       │
  │              → all_cls_scores(6,B,50,3) / all_pts_preds(6,B,50,20,2)    │
  │       [M11] get_bboxes → coder.decode(preds_dicts[-1])                  │
  │              sigmoid → topk(50) → labels=idx%3 → denormalize → mask     │
  │       [M12] pred2result → result[0]["pts_bbox"]  (CPU tensors)           │
  │                                                                        │
  ├─ M13 解析：keep = scores>0.3；取 img_metas[0].data[0][0]                 │
  │    链0 (m0,m1)→(m1,-m0,0)；链A e2i=lidar2img[0] @ inv(lidar2ego)        │
  │    → u=pr0/z*sx, v=pr1/z*sy → z>0 & 边界掩码 → cv2.polylines            │
  │    → 底图：--video-as-background ? VideoCapture.read() : cv2.imread(pkl) │
  │    → cv2.putText(帧信息) → VideoWriter.write(canvas)                     │
  │                                                                        │
  └─ [旁路] M14 dump_model_output.py / maptr2_postprocess.py / C++ 后处理      │
```

### 2.2 逐级数据流与张量形状（车道线 `divider` 视角）

| # | 模块 | 输入 | 输出 | 形状 / 数值 |
|---|---|---|---|---|
| D1 | M01 | 6 个 jpg 路径 | 6 张 BGR 图 | 原始 1600×900×3 |
| D2 | M03 | `results['img_filename']` | `results['img']` | list[6] of `(900,1600,3)` uint8 |
| D3 | M04 | 上一步 | 缩放图 + `lidar2img'` | `(450,800,3)` ×6；`lidar2img' = diag(0.5,0.5,1,1) @ lidar2img` |
| D4 | M05 | 缩放图 | `img` tensor + `img_metas` | `[1,6,3,480,800]` float32（实测）；`img_shape=[(480,800,3)]×6`，`ori_shape=(450,800,3)` |
| D5 | M08 | `[1,6,3,H,W]` | `img_feats` | squeeze→`[6,3,H,W]` → ResNet50 stage4 `[6,2048,h,w]` → FPN `[6,256,h,w]` → view `[1,6,256,h,w]` |
| D6 | M09 | `mlvl_feats`, `img_metas` | `bev_embed`, `depth` | `bev_embed (1,20000,256)`；`depth` 68 个深度 bin（`dbound [1,35,0.5]`, downsample2） |
| D7 | M10 | `bev_embed` + query | `hs`, `inter_states` | 测试时 `num_vec=50` → query = `instance_embedding[0:50]` (50,1,512) + `pts_embedding` (1,20,512) → flatten `(1000,512)`；`hs (6,1,1000,256)`。注意 config 里 `num_query=900` 与实际 `50×20=1000` 不一致，实际由 `query_embed_type='instance_pts'` 分支决定 |
| D8 | M10 | `hs[lvl].view(1,50,20,-1)` | `all_cls_scores` / `all_pts_preds` | `(6,1,50,3)` / `(6,1,50,20,2)`，**归一化 `[0,1]`** |
| D9 | M11 | 最后一层 `[-1]` | 50 条候选 | `cls_scores.sigmoid()` → `view(-1).topk(50)`；`labels=idx%3`，`bbox_index=idx//3` |
| D10 | M11 | 归一化点 | 米制折线 | `denormalize_2d_pts`：`m0=x_n*30-15, m1=y_n*60-30`；`post_center_range` 掩码 |
| D11 | M12 | 上述张量 | `result[0]["pts_bbox"]` | `pts_3d(50,20,2)`, `scores_3d(50,)`, `labels_3d(50,)`, `boxes_3d(50,4)` |
| D12 | M13 | `pts_3d`, `scores`, `labels`, `img_metas` | 图像折线 | `keep` 布尔掩码（frame0 = 10 条，其中 divider 6 / boundary 4） |
| D13 | M13 | `ego2img` | 像素点列 | `(20,4) → (u,v)`，乘 `sx=1600/800=2.0, sy=900/480=1.875`，`z>0` 过滤 |
| D14 | M13 | canvas | mp4 帧 | `cv2.polylines` + 标签 + 帧信息 → `VideoWriter` |
| D15 | M14 | `pts_3d` | world point list | `wx=c*ex-s*ey+tx`, `wy=s*ex+c*ey+ty`（`ex=m1, ey=-m0`） |

### 2.3 车道线实例追踪（frame 0 的真实数值）

`outputs/dump_frame0.json` 中第一条 `divider`：

```json
{"label": 0, "label_name": "divider", "score": 0.9428054690361023,
 "pts_bev_shape": [20, 2],
 "pts_bev_first2": [[12.3940, 29.9790], [12.4460, 27.3720]],
 "pts_world_first2": [[389.3130, 1157.0410], [390.1660, 1159.5060]]}
```

解读（把静态契约和动态数据流对上）：

- `pts_bev_first2` 是 `(m0,m1)`：`m0≈12.39 m`（自车**右侧** 12.4 m）、`m1≈29.98 m`（**前方** 30 m），位于 `pc_range` 边界；
- score `0.943 > 0.3` → 被 `keep` 保留（`num_raw=50 → num_kept=10`）；
- 轴变换 → ego `(x=29.98, y=-12.39, z=0)`；
- ego pose `[411.3039, 1180.8904, yaw=-1.9236]` → world `(389.313, 1157.041)`；
- AR 侧同一 ego 点乘 `ego2img` 得到像素 `(u,v)`，画成蓝色折线（20 点有序，不是散点）。

**方程形式**：本链路原生输出是 **point list `(20,2)`**，不含解析方程。若下游要 `y = c0 + c1·x + c2·x² + c3·x³`（ego 局部系三次多项式）或样条，需新增 `LaneCurveFitter`（§2.6.3，📐 设计，未实现）。

### 2.4 坐标变换链（三条，共用一次轴变换）

```
pts_3d (m0, m1)  ──链0: (m1, -m0, 0)──>  ego (x前, y左, z上)
        ├─ 链A: ego2img = lidar2img[0] @ inv(lidar2ego)   → u=pr0/z*sx, v=pr1/z*sy  → AR
        ├─ 链B: [wx,wy] = R(yaw)·[ex,ey] + [tx,ty]        → 后处理/规控（world）
        └─ 链C: 由 20 点拟合曲线方程（设计扩展）          → 规控横向控制
```

- 链 A 的 `inv(lidar2ego)` 修正 LiDAR 原点 1.840 m 高度导致的**悬空**；`sx,sy` 由 `img_shape` 映回原图 1600×900。
- 链 B 的 yaw 由四元数 `[w,x,y,z]` 求：`atan2(2(qw·qz+qx·qy), 1-2(qy²+qz²))`。
- 缺链 0 会得到**横在路面（90° 旋转）**的线；用 `+m0` 会得到左右镜像。三条 bug 均由 AR 目视定位。

### 2.5 可视化分支（三条路径，输入输出对照）

| 路径 | 脚本 | 输入 | 输出 | 用途 |
|---|---|---|---|---|
| 官方 BEV（7.1） | `/home/wayne/maptr2_work/scripts/runpy_vis_with_inverse_patch.py` | config + 权重 + pkl | `/home/wayne/maptr2_work/outputs/demo_mini.mp4` | 6 相机 BEV 全景 + GT/预测，看全局 |
| **在线 AR（7.2，本文主链路）** | `/home/wayne/maptr2_work/demo/maptr2_ar_demo.py` | 上面全部模块 | `/home/wayne/maptr2_work/outputs/demo_ar.mp4` | 反投影到 CAM_FRONT 目视验证坐标系 |
| Orin 回传离线 AR | `/home/wayne/maptr2_work/deploy/ar_validate_offline.py` | `records/<run>/{frames/,meta.json,detections.json}` | `outputs/demo_ar_orin.mp4` | 🧪 不跑模型、纯 numpy 复刻链 A |

AR 绘制细节（`project_and_draw:268-299`）：`valid=(z>0)&(0≤xs<W)&(0≤ys<H)`、`valid.sum()<2` 丢弃、
`CLASS_COLORS[cls%4]`（BGR）、`cv2.polylines(..., LINE_AA)`、`--label` 时在首点叠加 `name score`，
左上角 `MapTRv2 AR | frame N | dets M/K`。`M<K` 常是物理正确（后方元素 `z<0` 被过滤）。

### 2.6 后处理 / 部署供数（point list → 下游）

#### 2.6.1 三种输出形态（接口边界）

| 形态 | 产出者 | 坐标状态 | 后处理前必须补 |
|---|---|---|---|
| **L0-a** PyTorch 高层结果 | M12 `result[0]["pts_bbox"]` | 米制 `(m0,m1)`、N=50 | 阈值 + 链 0 + 链 B |
| **L0-b** engine head 原始张量 | M10 `all_cls_scores`/`all_pts_preds` | sigmoid 归一化 `[0,1]` | C++ 侧补 topk(50)、`labels=idx%3`、反归一化、`post_center_range`、阈值 |
| **L1** 解析后 | `ModelParser.parseMapElement` | `Detection{label,score,center,pts_world}` | 交 `map_post` / `tracker` |

#### 2.6.2 车道线 point list 消费链（现有实现）

`maptr2_postprocess.py::__call__`：
`keep = scores>=0.3` → 逐条 `world = _ego_to_world(pts, ego_pose)` → `_simplify(RDP, tol=0.2)` →
`MapElement(label, points, score)` → `_associate`（同 label + Chamfer `<1.5 m` 匹配，`_resample` 对齐点数后 EMA `α=0.6`）→
输出 `[{label, points(K,2), score, track_id}]`。C++ 侧 `parser.hpp` 逐行对应并额外算 `center = mean(pts_world)`。

> ⚠️ **设计不一致 D-01（P1，待修）**：`maptr2_postprocess.py` 的 `__call__` 把 `(m0,m1)` **直接**喂给
> `_ego_to_world`，未做链 0 的 `(m1,-m0)` 轴变换；而 `dump_model_output.py:139-140`、
> `cpp_postprocess/include/parser.hpp:31-32`、`maptr2_ar_demo.py:279-280` 都做了。
> 因此 Python 参考后处理产出的 world 折线相对其余三条链**旋转 90° 且左右镜像**。
> 单测 `test_ego_to_world` 只测静态函数本身，不会暴露此问题。
> 建议在 `__call__` 的 `for` 循环内、调 `_ego_to_world` 之前插入：
> ```python
> ego_pts = np.stack([np.asarray(pts, dtype=np.float32)[:, 1],
>                     -np.asarray(pts, dtype=np.float32)[:, 0]], axis=1)
> world = self._ego_to_world(ego_pts, ego_pose)
> ```
> 文档如实记录现状，未擅自改动已验证脚本（避免破坏既有单测/验证链）。

#### 2.6.3 方程形式（📐 设计扩展，未实现）

```
LaneCurveFitter.fit(points_world_or_ego, label==0) -> LaneCurve {
    int32  track_id;
    uint8  model_type;      // 0=poly3, 1=spline, 2=clothoid
    float64 c[4];           // y = c0 + c1*x + c2*x^2 + c3*x^3  (局部 Frenet 系)
    float64 x_start, x_end; // 有效区间，超出不得外推
    float64 rms_residual;   // 拟合残差，用于置信度门控
    float64 confidence;
}
```
要点：先由首末点/PCA 建立局部 Frenet 系再拟合（避免大 yaw 下 `dy/dx` 爆炸）；用 `rms_residual` 与
`x_start..x_end` 约束规控外推；**保留 20 点原始点序**，方程只是附加表示，不替代 point list。

### 2.7 时序与状态（动态设计的核心结论）

| 维度 | 事实 | 影响 |
|---|---|---|
| `queue_length` | **1** | 每帧独立，无多帧图像队列 |
| `video_test_mode` | **False** | `forward_test:336-337` 每帧把 `prev_frame_info['prev_bev']=None` → **无时序 BEV 融合** |
| `scene_token` 切换 | `forward_test:329-333` | 新场景时清 `prev_bev`；本链路已被上一条覆盖 |
| `can_bus` 差分 | `forward_test:340-347` | 因 `prev_bev is None` → `can_bus[:3]=0, can_bus[-1]=0`，自车运动补偿被禁用；`can_bus_mlp` 仍消费这 18 维 |
| `can_bus` in-place 覆写 | `get_data_info:1351-1358` | 直接改 pkl 内存对象，多帧之间共享状态；换 pkl / 多 worker 需独立副本 |
| 帧循环 | `maptr2_ar_demo.py:335-383` | `with torch.no_grad()`，`shuffle=False`，`max_frames` 截断，每 40 帧打印进度 |
| 帧对齐 | `ensure_input_video:142-167` | `--input-video` 帧数 ≠ pkl 帧数 → 用 pkl 的 CAM_FRONT 图重生成；`--video-as-background` 隐含 `--no-autogen` |
| **耗时（实测）** | 全量 242 帧 / **60.3 s** | **0.249 s/帧 ≈ 4.0 fps**（含读图、推理、投影、mp4 编码）；输出 `@10 fps` 是播放速率 |
| 单测 | `tests/maptr2_unit_test.py` | `5 passed, 0 failed`，失败返回非 0 |
| 时间戳 | `info['timestamp']`（µs，采集时刻） | 部署给规控时必须用采集时刻，不用接收时刻 |

---

## 3. 关键要点与避坑点

### 3.1 关键要点

1. **推理输入是 pkl 指向的 6 张 jpg，不是 mp4**。`--input-video` 默认只做帧数对齐/底图；要让它当底图必须 `--video-as-background`。
2. **复用官方 pipeline 而非手写读图**：0.5 缩放、`lidar2img` 同步缩放、归一化、`can_bus`/`camera_intrinsics` 收集全部与训练一致；自写 OpenCV 读图会丢元数据。
3. **模型输出是矢量 point list，不是分割图/方程**，20 点有序、z 隐含 0、米制已反归一化；阈值在脚本侧。
4. **一次轴变换、两条链分叉**，避免符号错误重复引入。
5. **权重自包含**：`model.pretrained` 指向的 ResNet50 文件缺失不影响，因为 `build_pipeline` 置 `None` 且主权重含 318 个 backbone tensors。
6. **当前是纯单帧推理**：`queue_length=1` + `video_test_mode=False` + `can_bus` 清零，没有时序融合；跨帧身份连续性由后处理 `_associate` / C++ tracker 提供，不是模型给的。

### 3.2 避坑点（按模块归属）

| 模块 | 现象 | 根因 / 修复 |
|---|---|---|
| M02/M03 | 读图失败 | cwd 不是 `/home/wayne/maptr2_work/third_party/MapTR`；`data_path` 是相对路径 |
| M04 | 投影整体偏 | `lidar2img` 未乘 `scale_factor`；或用原始标定覆盖 pipeline 后的矩阵 |
| M05 | `img_metas` 取不到 | 必须 `data["img_metas"][0].data[0][0]`（双层 DataContainer） |
| M08 | 单前视 `Expected 4-dimensional input` | `extract_img_feat:85-86` 的 `img.squeeze_()` 把 `[1,1,3,H,W]` 挤成 3D；`--front-only` monkeypatch |
| M09 | `cusparseCreate(handle)` | torch1.9 cuSOLVER 与新驱动；`torch.inverse` → CPU patch（脚本内置） |
| M10→M11 | 把 `[0,1]` 当米 | 只导出 L0-b 时漏 `denormalize_2d_pts` |
| M11 | 以为 0.3 是模型阈值 | coder `score_threshold=None`，`topk(50)` 全给出 |
| M13 | 悬空 / 横置 / 镜像 | 链 A 缺 `inv(lidar2ego)`；链 0 缺 `(m1,-m0)`；用了 `+m0` |
| M13 | 蓝红颠倒 | OpenCV 是 BGR |
| M13 | `dets 0/15` 误判 bug | 元素在车后 `z<0` 被过滤，物理正确 |
| M14 | Python 后处理折线旋转 90° | **D-01**（§2.6.2），缺链 0 |
| M14 | 点序被打乱后 RDP/EMA 全错 | `(20,2)` 是有序折线，不可当无序点集排序 |
| 全链 | 以为有 centerline / 自由驾驶空间 / 导流线 | `num_classes=3`，把 `label=3` 当中心/导流线会静默语义错误 |
| 部署 | 离线 AR 与在线不一致 | 回传 `lidar2img` 必须是 0.5 缩放**之后**的矩阵 |

---

## 4. 验证链（命令行级，绝对路径）

```bash
# V1 环境 + 权重 + pkl 自检
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python -c 'import pickle,torch; d=pickle.load(open(\"/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl\",\"rb\")); print(len(d[\"infos\"]), list(d[\"infos\"][0][\"cams\"].keys())); ck=torch.load(\"/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth\",map_location=\"cpu\"); print(len(ck[\"state_dict\"]), ck[\"meta\"][\"epoch\"])'"

# V2 单帧张量 dump（验证 M10→M12 的 shape 与数值基准）
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/third_party/MapTR && export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR && python /home/wayne/maptr2_work/deploy/dump_model_output.py --config /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py --checkpoint /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl --out /home/wayne/maptr2_work/outputs/dump_frame0.json --frame 0 --score-thresh 0.3"

# V3 5 帧 AR 冒烟（验证 M01~M13 全链路）
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/third_party/MapTR && export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR && python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 --out /home/wayne/maptr2_work/outputs/design_smoke.mp4 --max-frames 5 --score-thresh 0.3 --fps 10 --label"

# V4 后处理单测（M14）
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/tests && python maptr2_unit_test.py"

# V5 C++ 后处理（M14 的部署形态）
wsl -d UniAD bash -lc "cd /home/wayne/maptr2_work/cpp_postprocess && cmake -S . -B build && cmake --build build && ./build/maptr2_pp"

# V6 全量 AR（E1）
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/third_party/MapTR && export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR && python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 --out /home/wayne/maptr2_work/outputs/demo_ar.mp4 --score-thresh 0.3 --fps 10 --label"
```

**判据**：V2 `raw dets: 50, kept(>=0.30): 10`，`pts_3d_shape=[50,20,2]`；
V3/V6 `WROTE ... : N frames`、`avg` 投影/帧 > 0、`demo_ar.mp4` 抽帧线贴地且沿车道纵向；
V4 `5 passed, 0 failed, 5 total`；V5 四段演示输出。

---

## 5. 状态边界（不包装成已完成）

| 环节 | 状态 | 依据 |
|---|---|---|
| M01~M13 完整链路（图像 → point list → AR 像素折线） | ✅ 本机已验证 | 242 帧 60.3 s，`demo_ar.mp4` 42 MB，avg 6.9 投影/帧 |
| M10/M11/M12 张量形状与数值契约 | ✅ 本机已验证 | `dump_frame0.json`，`num_raw=50 / num_kept=10` |
| M14 Python / C++ 后处理解析层 | ✅ 本机已验证（但存在 D-01 偏差） | 单测 5 passed；`./build/maptr2_pp` |
| 权重 / config / 资产清单与 734 tensors | ✅ 本机已核对 | `torch.load` 前缀统计、`meta` 字段 |
| `LaneCurveFitter` 方程形式 | 📐 设计，未实现 | §2.6.3 |
| L0-b 的 C++ 侧 topk / 反归一化 | 📐 设计，未实机 | 部署手册 §2.1 |
| `FreeSpaceBuilder` / `DrivableArea.msg` | 📐 设计，未实机 | AR 详解文档 §6.3.2 |
| ONNX / TensorRT / Orin 实机 | 🧪 待实机 | 本机 sm_89 无 onnx/trtexec；Orin sm_87；`CustomMSDeformableAttention`/`LSSTransform` 高风险算子 |
| 自采真实视频 + 自车真实标定 | 🧪 待用户提供 | 借用 nuScenes 标定只能证明链路跑通，AR 几何必然错位 |

---

## 6. 交付文件清单

| 文件 | 位置 | 作用 |
|---|---|---|
| 本文 | 工作区根 + WSL `/home/wayne/maptr2_work/docs/` | 车道线端到端静态 + 动态设计文档 |
| `maptr2_ar_demo.py` | 工作区根 + `demo/` | M13 主实现（也是 M01~M12 的驱动） |
| `dump_model_output.py` / `ar_validate_offline.py` | `deploy/` | L0-a 解析基准 / 离线 AR |
| `maptr2_postprocess.py` / `cpp_postprocess/` | 工作区根 + `demo/` `tests/` `cpp_postprocess/` | M14 后处理与 C++ 部署形态 |
| `build_custom_video_infos.py` | 工作区根 + `scripts/` | 自定义视频接入（M01 的替代数据源） |
| `MapTRv2_AR可视化原理与后处理数据接口详解.md` | 工作区根 + `docs/` | 坐标链、18 条避坑、部署供数契约 |
| `MapTRv2_脚本清单与验证操作顺序.md` | 工作区根 + `docs/` | 全量脚本清单与验证顺序 A~J |
| `MapTRv2_车道线端到端流程图.html` | 工作区根 + `docs/` | 可视化流程图；图后附「环节 → 代码位置对照」；文末附录 A 模型结构 / B 训练数据集 |

---

## 7. 附录 A · 环节代码位置速查（对应流程图）

约定 `$REPO=/home/wayne/maptr2_work/third_party/MapTR`，`$ROOT=/home/wayne/maptr2_work`。

| 流程图环节 | 精确代码位置 |
|---|---|
| pkl 帧组装 / `lidar2img` | `$REPO/projects/mmdet3d_plugin/datasets/nuscenes_offlinemap_dataset.py:1239`；`$REPO/projects/mmdet3d_plugin/datasets/nuscenes_map_dataset.py:1093/1163/1184` |
| 读图 | `$REPO/projects/mmdet3d_plugin/datasets/pipelines/loading.py:21/38/60/75` |
| 0.5 缩放（矩阵同步） | `$REPO/projects/mmdet3d_plugin/datasets/pipelines/transform_3d.py:348/366/375/379` |
| 归一化 / pad32 / Collect3D | 同文件 `:120` / `:8,38` / `:258,304,332` |
| detector 入口 | `$REPO/projects/mmdet3d_plugin/maptr/detectors/maptrv2.py:14/322/385`（`extract_img_feat :75`，squeeze bug `:86`） |
| ResNet50 / FPN | `.../site-packages/mmdet/models/backbones/resnet.py:305`；`.../site-packages/mmdet/models/necks/fpn.py:10` |
| Transformer / LSS / DepthNet | `$REPO/projects/mmdet3d_plugin/maptr/modules/transformer.py:35/315`；`modules/encoder.py:1044/1109`、`DepthNet :767/827` |
| Decoder × 6 | `$REPO/projects/mmdet3d_plugin/maptr/modules/decoder.py:10/23/90` |
| Head / coder | `$REPO/projects/mmdet3d_plugin/maptr/dense_heads/maptrv2_head.py:78/279/895`；`$REPO/projects/mmdet3d_plugin/core/bbox/coders/nms_free_coder.py:187/223/239-248/265` |
| dump JSON | `$ROOT/deploy/dump_model_output.py:98/112/118/167` |
| AR 轴变换 + 投影 | `$ROOT/demo/maptr2_ar_demo.py:268/279/280/293`，矩阵 `:349-351`，主循环 `:344-369` |
| world 后处理（Python / C++） | `$ROOT/demo/maptr2_postprocess.py:112/117`（D-01 在 `:117` 缺轴变换）；`$ROOT/cpp_postprocess/include/parser.hpp:21`、`src/main.cpp:17/20/39` |
| 离线回传验证 | `$ROOT/deploy/ar_validate_offline.py:58/73/118` |

## 8. 附录 B · 模型结构与训练数据集

**模型结构**：`MapTRv2`（camera-only）→ `ResNet50(depth=50, out_indices=(3,), frozen_stages=1)` → `FPN(2048→256, num_outs=1)` → `MapTRPerceptionTransformer(embed_dims=256)` → `LSSTransform(dbound=[1,35,0.5], voxel_size=[0.15,0.15,20], downsample=2)` + `MapTRDecoder(6 layers, 8 heads, CustomMSDeformableAttention)` → `MapTRv2Head(num_classes=3, one2one=50×20pts, code_size=2)` → `MapTRNMSFreeCoder(topk50, idx%3, denormalize, post_center_range)`。权重 `maptrv2_nusc_r50_24ep.pth` 共 734 tensors（backbone 318 / neck 4 / head 412），`meta`: epoch 24、iter 21120、8×RTX3090、best chamfer mAP 0.6106548（epoch 22）。

**训练数据与预训练**：
- ResNet50 分支配置 ImageNet-1k 预训练 `ckpts/resnet50-19c8e357.pth`；本机文件缺失但不影响推理（主权重含 backbone，`build_pipeline` 将 `pretrained` 置空）。
- LSS / Decoder / Head 无独立预训练，随主权重在 **nuScenes v1.0-trainval 训练集**（700 train scenes，6 相机，1600×900，关键帧 2 Hz）联合训练；`use_lidar=False`，BEV 域 `[-15,15]×[-30,30]` m。
- 地图 GT 来自 **nuScenes map expansion v1.3**：`road_divider/lane_divider → divider(0)`、`ped_crossing → 1`、`road_segment/lane 轮廓 → boundary(2)`、`centerline(3)` 仅 GT 不输出；映射定义见 `nuscenes_map_dataset.py:493-506`，离线消费见 `nuscenes_offlinemap_dataset.py:578-586`。
- 训练超参：`AdamW lr=6e-4`（backbone ×0.1）、cosine + 500-iter warmup、`samples_per_gpu=4`、8 GPU、fp16、24 epochs、`queue_length=1`、`fixed_ptsnum_per_line=20`。
- 本机 mini（242 train + 162 val 帧）只用于 demo 验证，**不是训练集**；`map_ann_file` 只供官方 chamfer/AP 评估，demo/AR/后处理不涉及。
