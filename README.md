# MapTRv2 复现、AR 可视化与部署资料库

本仓库沉淀了在 **WSL 2 / Ubuntu + conda `MapTRv2`** 环境下独立复现 MapTRv2 mini demo 的完整过程：环境搭建、推理验证、官方 BEV 可视化、前视 AR 投影、自定义视频接入、Python/C++ 后处理，以及面向 Orin 的部署路径与软件设计文档。

所有命令均以**绝对路径**给出，区分 **【Win-PowerShell / Git Bash】** 与 **【WSL】**。WSL 工作目录统一为 `/home/wayne/maptr2_work/`，Windows 工作区为 `C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/`。

## 状态约定

| 标记 | 含义 |
|---|---|
| ✅ | 本机已实跑验证（有输出文件或命令回显佐证） |
| 🧪 | 工程路径已写清，但需目标机（Orin / TensorRT）实机验证 |
| 📐 | 设计稿，尚未实现 |

## 仓库内有什么

### 文档（工作区根目录）

- [MapTRv2_依赖来源与环境搭建全过程.md](<./MapTRv2_依赖来源与环境搭建全过程.md>) — **从零重建环境**：原库链接与分支、版本矩阵、Windows→WSL 配置、wheel 断点续传、CUDA/GCC 编译、权重数据获取、15 条踩坑。
- [MapTRv2_操作手册.md](<./MapTRv2_操作手册.md>) — 环境搭建、7.0 mini 推理、7.1 BEV 可视化、7.2 AR、7.3 单测、第 8 章 C++ 后处理、FAQ 与踩坑记录。
- [MapTRv2_部署操作手册.md](<./MapTRv2_部署操作手册.md>) — 本地推理与输出解析、ONNX/TensorRT/Orin 路径、规控输出契约、Orin 回传 AR 验证。
- [MapTRv2_数据集制作与AR可视化流程.md](<./MapTRv2_数据集制作与AR可视化流程.md>) — pkl 格式、242/404 帧来源、自定义数据集、单前视、完整命令链。
- [MapTRv2_自定义视频接入与推理配置.md](<./MapTRv2_自定义视频接入与推理配置.md>) — 非 nuScenes 视频的字段清单、标定约定、6 路 / 单前视完整命令。
- [MapTRv2_AR可视化原理与后处理数据接口详解.md](<./MapTRv2_AR可视化原理与后处理数据接口详解.md>) — 源码级坐标链、类别契约、18 条避坑、部署供数接口。
- [MapTRv2_车道线端到端软件设计文档（静态与动态）.md](<./MapTRv2_车道线端到端软件设计文档（静态与动态）.md>) — 14 模块静态结构、15 级张量流、调用时序、时序状态、附录（代码位置 / 模型结构 / 训练数据集）。
- [MapTRv2_车道线端到端流程图.html](<./MapTRv2_车道线端到端流程图.html>) — 直观流程图，图后附「环节 → 代码位置对照」表，文末附录模型结构与训练数据集。
- [MapTRv2_脚本清单与验证操作顺序.md](<./MapTRv2_脚本清单与验证操作顺序.md>) — 全量脚本盘点、A~K 验证顺序与产物清单。
- [MapTRv2_Git上传与双端协作避坑手册.md](<./MapTRv2_Git上传与双端协作避坑手册.md>) — Git 上传流程、Win/WSL 环境矩阵、代理/TLS 故障树、API 上传、凭据与中文路径处理。

### 脚本与代码

- `third_party/MapTR/` — **MapTRv2 源码快照**（913 文件 / 14 MB，`hustvl/MapTR` 的 `maptrv2` 分支；裁剪掉 `*.so` / `*.o` / `__pycache__` / `build` / `dist` 等编译产物）。来源与重建方法见「依赖来源与环境搭建全过程」。
- `maptr2_ar_demo.py` — 核心 AR 脚本：逐帧推理 → `pts_3d` 反投影到 CAM_FRONT → 彩色折线 + 标签，输出 mp4。内置 `torch.inverse` CPU patch、`ego2img` 贴地修正、`(m1,−m0)` 轴序修正、`--front-only`、`--video-as-background`。
- `maptr2_postprocess.py` / `maptr2_unit_test.py` — Python 参考后处理与独立单测 runner。
- `build_mini_infos.py` / `build_custom_infos.py` / `build_front_only_pkl.py` / `build_custom_video_infos.py` — info pkl 生成与筛选。
- `deploy/` — `dump_model_output.py`（✅ 输出 `dump_frame0.json`）、`export_onnx.py`、`ar_validate_offline.py`。
- `cpp_postprocess/` — Eigen3 + C++17 后处理：解析器、`MapElement`、`TrackedObject`、Hungarian 关联、CA 卡尔曼（位置/速度/加速度 + 协方差）。
- `wsl_*.sh` / `check_*.sh` / `verify_*.sh` — 环境安装、编译、路径校验、同步与冒烟脚本（详见脚本清单文档）。

## 权重与数据（**不在本仓库内**）

`.gitignore` 排除了 `ckpts/`（561 MB）、`data/`（493 MB）、`inputs/`（89 MB）、`outputs/`（1.2 GB）、`scripts/wheels/`（2 GB）以及 conda 环境（6.9 GB）和 `*.pth / *.pkl / *.mp4` 等大文件；仓库保留脚本、文档、MapTRv2 源码快照与样例图。**从零获取方式见 [依赖来源与环境搭建全过程](<./MapTRv2_依赖来源与环境搭建全过程.md>)**。复现时需自行准备：

| 资产 | 本地路径 | 说明 |
|---|---|---|
| 主权重 | `/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth` | 484,938,157 B / 734 tensors；官方 MapTRv2 release |
| nuScenes mini | `/home/wayne/maptr2_work/data/nuscenes/` | `v1.0-mini` + `nuscenes_map_infos_temporal_mini.pkl` |
| 前视对齐视频 | `/home/wayne/maptr2_work/inputs/cam_front_mini.mp4` | 由 mini pkl 的 242 帧 CAM_FRONT 生成，与 pkl 严格对齐 |
| 可选 map expansion v1.3 | 同上数据目录 | 仅官方 chamfer/AP 评估需要；demo/AR/后处理不需要 |

`model.pretrained.img` 指向的 `ckpts/resnet50-19c8e357.pth` 本机缺失但**不影响推理**：主权重已包含全部 backbone 参数。

## 运行环境

- WSL 发行版：`UniAD`；conda 环境：`MapTRv2`
- Python 3.8 / PyTorch 1.9.1+cu111 / CUDA 11.1 / mmcv-full 1.4.0 / mmdet 2.14.0 / mmdet3d 0.17.2 / OpenCV 4.6.0
- 本机 GPU：RTX 4080（sm_89）；Orin 为 sm_87，engine 不可互拷

## 最小复现（6 相机 AR）

```bash
wsl -d UniAD -- bash -lc 'source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/third_party/MapTR && export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR && python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 --out /home/wayne/maptr2_work/outputs/demo_ar.mp4 --score-thresh 0.3 --fps 10 --label'
```

实测：242 帧 / 60.3 s，平均 6.9 个投影检测每帧，`demo_ar.mp4` 约 42 MB。单前视加 `--front-only`；非 nuScenes 视频见「自定义视频接入」手册。

## 凭据与隐私

手册中的 nuScenes 账号信息已脱敏。真实凭据仅保存在本地 `.local_nuscenes_credentials.md`（已列入 `.gitignore`，不会上传）。如需下载数据，请在该文件读取或改用环境变量临时输入，不要把明文写回任何受版本控制的文档。

GitHub PAT 仅通过环境变量传递给一次性上传脚本，脚本运行后删除；未写入 `.git/config`、仓库文件或任何文档。用完请到 GitHub Settings → Developer settings 撤销。

## 已知边界

- `queue_length=1`、`video_test_mode=False`：逐帧独立推理，无时序 BEV 融合；跨帧 ID 由后处理补。
- 本权重只输出 `divider(0)` / `ped_crossing(1)` / `boundary(2)`；自由驾驶空间、导流线、中心线不是模型输出类别。
- D-01（P1 待修）：`demo/maptr2_postprocess.py:117` 缺 `(m1,−m0)` 轴变换，与其余三条链不一致；为保护既有验证链未擅自改动。
- ONNX / TensorRT / Orin 实机、`LaneCurveFitter` 曲线拟合、`FreeSpaceBuilder` 均为设计或待实机项，未包装成已完成成果。
