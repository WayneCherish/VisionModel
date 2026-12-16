# MapTRv2 脚本 / 代码清单 与 已实现验证的操作顺序

> 本文是全项目**交付物总索引**：把散落的脚本按"用于什么验证"归类，并给出每一类已跑通的**命令级操作顺序**。
> 全部路径为绝对路径。Windows 源目录 = `C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/`，
> WSL 运行目录 = `/home/wayne/maptr2_work/`。三份手册是命令细则的出处，本文负责"按验证目标串起来"。

---

## 0. 运行环境与状态图例

| 项 | 值 |
|---|---|
| WSL 发行版 | `UniAD`（默认；`Ubuntu` 已停机） |
| conda 环境 | `MapTRv2`：Python 3.8.20 / torch 1.9.1+cu111 / mmcv-full 1.4.0 / numpy 1.24 |
| 后处理单测可用环境 | `base` 的 `/home/wayne/miniconda3/bin/python`（只需 numpy，无需 ML 栈） |
| C++ 工具链 | g++ 11.4 + Eigen3 + cmake（WSL 实机已装） |
| 工作根 | `/home/wayne/maptr2_work`（`scripts/` `demo/` `deploy/` `tests/` `cpp_postprocess/` `docs/` `outputs/` `inputs/` `data/` `ckpts/`） |
| 官方仓库根 | `/home/wayne/maptr2_work/third_party/MapTR`（**所有官方脚本必须从此目录运行**） |

**状态图例**：

| 标记 | 含义 |
|---|---|
| ✅ **已验证** | 本机实跑通过，命令可直接复现 |
| 🧪 **实验性** | 语法检查通过，但依赖 Orin / ONNX 工具链，待实机 |
| 🗄 **一次性历史** | 部署/排错过程中用过，使命已完成，不需再跑（留档备查） |
| ❌ **弃用** | 已被替代，勿用 |

---

## 1. 总览统计与双端映射

| 类别 | Windows 源 | WSL 运行副本 | 数量 |
|---|---|---|---|
| Python 脚本 | 工作区根 + `deploy/` | `scripts/` `demo/` `deploy/` `tests/` | 23 |
| Bash 脚本 | 工作区根 | `scripts/`（部分）+ 直接 `/mnt/c/...` 运行 | 67 |
| C++ 代码 | `cpp_postprocess/` | `cpp_postprocess/`（含 `build/`） | 7 源码 + CMakeLists |
| 文档 | 工作区根 9 份手册 + 1 份流程图 HTML + 本文 | `docs/` 9 md + 1 html | 10+1 |
| 产物 | — | `outputs/*.mp4` `inputs/*.mp4` `data/nuscenes/*.pkl` `dump_frame0.json` | 见 §5 |

**双端同步关系**：Windows 侧是"源"，WSL 侧是"运行副本"。核心脚本已同步到
`~/maptr2_work/{scripts,demo,deploy,tests,cpp_postprocess}/`；大量一次性 `.sh` 只在 Windows 侧，
通过 `wsl -d UniAD bash /mnt/c/.../xxx.sh` 执行，不需要同步。

---

## 2. 分类清单（脚本 → 验证什么）

### 2.1 环境部署与依赖验证（🗄 一次性历史，全部 ✅ 已完成）

这 30+ 个 `.sh` 是 2026-12-06 建独立 `MapTRv2` 环境时的**逐步探针/安装器**，按执行顺序留档；
环境已建成，不需重跑。对应 `MapTRv2_操作手册.md` 第 2~4 章 + 13 条踩坑经验。

| 阶段 | 脚本（Windows 工作区根） | 验证/解决什么 |
|---|---|---|
| 初始环境核查 | `env_probe.sh` `env_probe2.sh` `env_probe3.sh` `env_probe.py` `wsl_probe_toolchain.sh` `wsl_probe_cuda.sh` | WSL 发行版、conda 环境清单、GPU/驱动、CUDA 可用性 |
| 依赖可得性 | `wsl_check_wheels.sh` `wsl_check_legacy_wheels.sh` `wsl_check_build.sh` `wsl_test_mirrors.sh` `wsl_check_ckpt.sh` | torch1.9/mmcv1.4 wheel 是否存在、pip 镜像速度、权重文件状态 |
| 目录与源码 | `wsl_setup_dirs.sh` `wsl_clone_env.sh` `wsl_fetch_repo.sh` `wsl_fetch_annotations.sh` | 建 `~/maptr2_work` 目录树、clone→改 py3.8、codeload 下 maptrv2 分支、下 train/val 标注 pkl |
| 主安装链 | `wsl_install_env.sh` `wsl_install_torch_manual.sh` `wsl_install_rest.sh` `wsl_install_final.sh` `wsl_install_extra.sh` | torch 2GB wheel 用 `curl -C -` 断点续传；mmcv/mmdet/mmdet3d/timm/shapely/nuscenes-devkit/av2 0.2.1 等 |
| CUDA 工具链 | `wsl_install_nvcc.sh` `wsl_apt_cuda.sh` `wsl_apt_cuda_root.sh` `wsl_install_gcc9.sh` `wsl_apt_gcc10.sh` | nvcc 11.5 头文件；GCC11 不兼容→gcc-10；`sudo` 卡密码→`wsl -u root` |
| 算子编译 | `wsl_compile_ops.sh` ~ `wsl_compile_ops6.sh` | GKT `GeometricKernelAttention` 编译；`TORCH_CUDA_ARCH_LIST=8.6`（sm_89 不被 torch1.9 支持） |
| 兼容修复 | `wsl_numba_shim.sh` `fix_yapf_and_smoke.sh` | numba 0.57 `numba.errors` shim；yapf 降到 0.30.0（mmcv1.4 的 `FormatCode(verify=)`） |
| 构建验证 | `wsl_verify_model.sh` `wsl_verify_model2.sh` `wsl_final_verify.sh` `wsl_verify_pkl.sh` | 核心包导入、CUDA 张量运算、**模型构建 40.6M 参数 / GPU 0.16 GB**、plugin 导入、pkl 可 load |

> 结论（已写入手册第 11 章）：`MapTRv2` 环境全栈导入 OK、GKT 算子编译 OK、`cuda True`（RTX 4080）。

### 2.2 权重获取与校验（✅ 已验证）

| 脚本 | 位置 | 验证什么 | 实测结论 |
|---|---|---|---|
| `wsl_verify_ckpt.sh` | Win 根 / WSL `scripts/` | 权重字节数与官方值比对 + 从 Win 侧 cp 入 WSL | `484,938,157 B` 精确匹配 |
| `verify_ckpt.py` | Win 根 / WSL `scripts/` | `torch.load` 打开权重，检查顶层结构与张量数 | 734 张量，无损坏 |
| `wsl_load_ckpt_model.sh` | Win 根 / WSL `scripts/` | 构建模型 + `load_checkpoint`，验证权重/结构匹配 | 无 shape 警告，GPU 就绪 |
| `wsl_try_ckpt.sh` `wsl_test_proxy_ckpt.sh` | Win 根 | 🗄 探测 WSL 内 Google Drive / 代理可达性（结论：WSL 不通、Win 端直连可下） | 一次性 |
| `wsl_check_ckpt.sh` | Win 根 | 🗄 下载中途检查文件 | 一次性 |

权重最终文件：`/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth`（463 MB）。
下载经验见 `MapTRv2_操作手册.md` 第 6 节（Win 端 `drive.usercontent.google.com` + `confirm=t`）。

### 2.3 数据集制作与校验（✅ 已验证）

| 脚本 | 位置 | 验证什么 | 实测结论 |
|---|---|---|---|
| `build_mini_infos.py` | Win 根 / WSL `scripts/` | 从 train pkl 按 mini sample token 过滤出 242 帧 info pkl（含预存地图 GT annotation） | `28130 → 242`，cam 路径 `60 exist / 0 miss` |
| `link_mini_data.sh` | Win 根 / WSL `scripts/` | 在仓库 `data/nuscenes/` 铺符号链接到真实 mini 数据 | 6 条链接，cam 文件 `60/0` |
| `build_custom_infos.py` | Win 根 / WSL `scripts/` | **换一批帧**：`--preset all404` / `--scenes` / `--step` / `--nframes` 四种筛选 | 404 / 80→27 / 60 帧均实测生成成功 |
| `build_front_only_pkl.py` | Win 根 / WSL `scripts/` | 生成只含 `CAM_FRONT` 的单相机 pkl（dataset 按 `cams.items()` 动态加载） | 242 帧，1.9 MB |
| `build_custom_video_infos.py` | Win 根 / WSL `scripts/` | **非 nuScenes 自采视频接入**：拆帧 + `calib.json` → info pkl；`--mode 6cam/front`、`--videos`、`--export-calib` | ✅ 2026-12-09 实跑：5 帧 6 路 / 单前视 pkl 均生成成功 |
| `check_mini_token_overlap.py` `inspect_paths.py` `verify_paths.py` | Win 根 | 🗄 排查 mini token 交集、pkl 内 `data_path` 前缀拼接问题 | 一次性，修了 `miss:30` 误报 |
| `check_real_paths.sh` `sync_scripts.sh` `sync_and_verify_fix.sh` `final_sync_check.sh` `sync_val_pkl_fix.sh` `wsl_copy_demo.sh` | Win 根 | 🗄 双端同步 + 路径一致性核对（用户实测"路径不准"时的修复链） | 一次性 |

产物 pkl 见 §5。**242 帧的来龙去脉**见 `MapTRv2_数据集制作与AR可视化流程.md` §1.2：
mini 404 帧被官方 trainval 拆成 train(242/6 scenes) + val(162/4 scenes)，合并才得 404。

### 2.4 mini 端到端推理验证（手册 7.0，✅ 已验证）

| 脚本 | 位置 | 验证什么 | 实测结论 |
|---|---|---|---|
| `wsl_run_mini_inference2.sh` | Win 根 / WSL `scripts/` | **核心**：mini pkl + 真实权重跑一帧前向，内置 `torch.inverse`→CPU patch | `dets=50`，divider 27 / ped 1 / boundary 22，score 0.009~0.976 |
| `wsl_run_mini_inference.sh` | Win 根 | 🗄 v1 版（未含 inverse patch，被 cuSOLVER 错误卡住） | 已被 v2 替代 |
| `inspect_det_results.py` | Win 根 / WSL `scripts/` | 解析 `pts_bbox` dict 的 `scores_3d`/`labels_3d`/`pts_3d` 并打印类别分布 | 修正了 v2 脚本 `det_groups=0` 误报 |
| `diag_inverse.py` | Win 根 / WSL `scripts/` | 诊断 torch1.9 cuSOLVER 与新驱动不兼容（4×4 逆矩阵报错） | 定位 monkeypatch 方案 |
| `run_inspect.sh` | Win 根 | 🗄 包装运行 inspect | 一次性 |

> 这一路证明了：**不需要 trainval / map expansion，mini 即可输出矢量地图检测结果**。

### 2.5 官方可视化验证（手册 7.1，✅ 已验证）

| 脚本 | 位置 | 验证什么 | 实测结论 |
|---|---|---|---|
| `make_mini_vis_cfg.py` | Win 根 / WSL `scripts/` | 生成 mini 版 config：替换 `ann_file` 为 mini pkl、去掉 `map_ann_file` | 绕开 val pkl / map expansion 依赖 |
| `runpy_vis_with_inverse_patch.py` | Win 根 / WSL `scripts/` | **wrapper**：不改官方脚本，启动前注入 `torch.inverse`→CPU patch 再 `runpy` 执行 `nusc_vis_pred.py` | 规避 `cusparseCreate(handle)` 报错 |
| `run_vis_mini_patched.sh` | Win 根 / WSL `scripts/` | 一键跑 mini 版 7.1（config 生成 + wrapper + 官方脚本） | 242 帧 / 211 s / 1.1 fps，2179 文件 |
| `run_vis_mini.sh` | Win 根 | 🗄 早期绕行尝试（未加 patch） | 一次性 |
| `copy_vis_png.sh` | Win 根 | 🗄 拷贝 `PRED_MAP_plot.png` 到 Win 侧查看 | 一次性 |
| `check_map_dep*.sh` `check_vis_*` `check_val_pkl_impact.sh` `check_mini_annotation.sh` `check_vectormap_init.sh` `verify_vis_pwd.sh` `verify_fixed_vis_cmd.sh` `verify_simple_cmd.sh` `run_fixed_vis_smoke.sh` | Win 根 | 🗄 **排错链**：定位"7.1 必须从仓库根运行 / val pkl 只影响官方评估 / map_ann_file 是自动生成 GT / 变量 `$` 漏写"等问题 | 一次性，结论已写进手册 |

产物：`~/maptr2_work/outputs/vis_pred_mini/`（PRED BEV 图、GT 图、6 相机环视）+ `demo_mini.mp4`。

### 2.6 AR 可视化验证（手册 7.2，✅ 已验证，**当前主交付**）

| 脚本 | 位置 | 验证什么 | 实测结论 |
|---|---|---|---|
| **`maptr2_ar_demo.py`** | Win 根 / WSL `demo/` | **核心**：逐帧真实推理 → 把 `pts_3d` 反投影到 CAM_FRONT → 彩色 polyline + 标签 + 帧信息，输出 AR 视频。内置 ① `torch.inverse` CPU patch ② `ego2img=lidar2img@inv(lidar2ego)` 贴地修正 ③ `(m1,-m0)` 轴序修正 ④ `--input-video` 显式且自动对齐 pkl ⑤ `--front-only` 单相机 pkl 生成 + squeeze bug patch ⑥ `--video-as-background` 用自采视频帧作 AR 底图（隐含 `--no-autogen`） | 全量 242 帧 60.3 s，avg 6.9 投影/帧，`demo_ar.mp4` 42 MB；单前视 5 帧 5.4 投影/帧；60 帧自定义 pkl 端到端 7.4/帧；**自定义风格 pkl 5 帧 8.4/帧、`--video-as-background` 8.4/帧，E1 默认路径未回归** |
| `maptr2_demo_video.py` | Win 根 / WSL `demo/` | ❌ **弃用**：主循环只有 `putText`+`write`，从不调用推理/绘图，产物 `demo_result.mp4` 只有左上角帧信息 | 已被 `maptr2_ar_demo.py` 完全替代，手册有醒目厘清 |

三处坐标系踩坑（悬空 / 90° 旋转 / 缩放）与诊断方法见 `MapTRv2_操作手册.md` 7.2 原理段。

### 2.7 后处理与单元测试（手册 7.3 / 第 8 章）

| 脚本 | 位置 | 验证什么 | 实测结论 |
|---|---|---|---|
| `maptr2_postprocess.py` | Win 根 / WSL `demo/` `tests/` | 阈值过滤 / Chamfer 去重 / RDP 简化 / ego→world / EMA 时序平滑（numpy-only，易移植 C++） | 被单测与 C++ 版分别验证 |
| `maptr2_unit_test.py` | Win 根 / WSL `tests/` | 5 个单测：Chamfer 自距离、共线 4→2 点、ego→world、阈值过滤、track_id 稳定 | ✅ **2026-12-09 复核**：补了独立 runner，实跑 `5 passed, 0 failed`（详见 §6） |
| `wsl_run_tests.sh` | Win 根 | 从 Win 侧 cp 两个文件到 `tests/` 并用 base python 跑单测 | ✅ 一次性包装 |

### 2.8 C++ 后处理参考实现（手册 8.4，✅ 已编译运行）

Windows 源 `cpp_postprocess/`，WSL 副本 `~/maptr2_work/cpp_postprocess/`（含 `build/` 产物）。

| 文件 | 验证什么 |
|---|---|
| `include/types.hpp` | 数据结构：`Detection` / `Belief`(6 维状态 + 6×6 协方差) / `Track` / `TrackedObject` |
| `include/parser.hpp` | **模型数据解析**：阈值 → `(m1,-m0)` 轴变换 → ego→world |
| `include/map_post.hpp` | 静态地图：Chamfer 去重 + RDP 简化 |
| `include/kalman.hpp` | CA 常数加速度 KF：predict / update(Joseph) / mahalanobis²，输出**位置/速度/加速度 + 各自标准差** |
| `include/association.hpp` | 匈牙利算法 O(n³) + 卡方门控（**目标 ID 分配**） |
| `include/tracker.hpp` | 跟踪器：预测→门控→ID 分配→KF 更新→生命周期（`n_init=3` / `max_age=10`） |
| `src/main.cpp` | 4 个演示 |
| `CMakeLists.txt` | C++17 + Eigen3 构建 |

**实测**（g++ 11.4 + Eigen3）：解析 yaw90° 前视 5/10m → world `(10,25)/(10,30)` ✅；
RDP 共线 4→2 点 ✅；KF `a=0.5` 在 t=1.2s 估到 `acc=0.56`、`std_pos=0.26` ✅；
丢 1 帧复现后 track 数=1、ID 复用 ✅。

### 2.9 部署链路脚本（🧪 实验性 / 待实机）

Windows 源 `deploy/`，WSL 副本 `~/maptr2_work/deploy/`。对应 `MapTRv2_部署操作手册.md`。

| 脚本 | 验证什么 | 状态 |
|---|---|---|
| `dump_model_output.py` | **输出内容解析**：dump 一帧 `pts_3d(50,20,2)` / `scores(50)` / `labels(50)` → 阈值(10 kept) → 轴变换 → ego→world，写 JSON | ✅ 已实跑，产物 `outputs/dump_frame0.json` |
| `export_onnx.py` | `torch.onnx.export` + `onnx.checker` 导出实验（opset 13） | 🧪 语法通过；本机无 onnx，且 `CustomMSDeformableAttention`/`LSSTransform` 高风险算子，待装依赖与实机验证 |
| `ar_validate_offline.py` | 读 Orin 回传记录 → 投影 + `(m1,-m0)` → 生成 `demo_ar_orin.mp4` 叠加跟踪 ID/协方差 | 🧪 语法通过，待 Orin 回传数据 |

### 2.10 文档维护补丁（🗄 一次性历史）

| 脚本 | 用途 |
|---|---|
| `patch_manual.py` `patch_71_simple.py` `patch_val_pkl_section.py` | 按行锚点精确改 `MapTRv2_操作手册.md`（规避全角空格导致 Edit 匹配失败） |

---

## 3. 九份文档与各自定位

| 文档 | WSL `docs/` 同名 | 回答什么 |
|---|---|---|
| `MapTRv2_操作手册.md` | ✅ | 全量主手册：环境部署、踩坑 13 条、7.0~7.3 全部验证、第 8 章 C++ 后处理架构、第 11 章验证汇总 |
| `MapTRv2_部署操作手册.md` | ✅ | 四阶段部署链路：本地推理+输出解析 → ONNX/TRT 导出与 Orin 部署 → 感知结果给规控 → Orin AR 验证（第 2~4 章标注"待实机"） |
| `MapTRv2_数据集制作与AR可视化流程.md` | ✅ | pkl 原理与 242 帧根因、4 种自定义数据集制作、前视单相机、数据集→推理→AR 完整命令 |
| `MapTRv2_自定义视频接入与推理配置.md` | ✅ | **非 nuScenes 自采视频**：pkl 字段清单、标定约定、6 路/单前视完整命令、踩坑 14 条、验证顺序 J |
| `MapTRv2_AR可视化原理与后处理数据接口详解.md` | ✅ | **AR 链路源码级梳理**：设计原理 / 技术选型 / 三条坐标链 / 18 条避坑 / 后处理分层数据契约（含自由驾驶空间派生与接口设计） |
| `MapTRv2_车道线端到端软件设计文档（静态与动态）.md` | ✅ | **软件静态 + 动态设计**：以车道线为例，14 个模块清单与资产/权重/config 清单、逐级张量 shape 数据流、调用时序、三条可视化分支、时序状态与耗时、验证链 V1~V6 |
| `MapTRv2_车道线端到端流程图.html` | ✅ | **直观流程图**：原始图像（1600×900）+ 标定依赖 → 缩放/pad（480×800）→ 模型 → 点列（50×20×2）→ AR / world 两条链；含尺寸与标定依赖速查表；**图后追加「环节 → 代码位置对照」（18 行，精确到文件:行号），文末附录 A 模型结构 / B 训练数据集与预训练来源** |
| `MapTRv2_依赖来源与环境搭建全过程.md` | ✅ | **从零重建环境**：原库链接与分支、版本矩阵、Windows→WSL 配置、wheel 断点续传、CUDA/GCC 编译、权重数据获取、15 条踩坑 |
| `MapTRv2_Python到嵌入式C++链路对比详解.md` | ✅ | **双端链路对比**：以 `maptr2_ar_demo.py` 为主线讲 Python 调用模型/解析张量/驱动 AR 三阶段，对照 C++ `parser/kalman/association/tracker/map_post` 实现，列 8 项可复用契约与 10 项工程化差异，重点标注 L0-b coder 缺口 |
| `MapTRv2_Git上传与双端协作避坑手册.md` | ✅ | **Git 上传流程与 Win/WSL 双端差异**：环境矩阵、代理/TLS 故障树、GitHub API 空仓库 bootstrap + 批量 blob/tree/commit、历史对齐、WSL 专项（路径映射/凭据/中文路径/换行符）、可复用命令 | 
| `MapTRv2_脚本清单与验证操作顺序.md`（本文） | ✅ | 全项目脚本索引 + 按验证目标的操作顺序 |

---

## 4. 已实现验证的操作顺序（命令级，全部绝对路径）

> 每类的命令按**从上到下**顺序执行。前置：WSL `UniAD` 发行版、`conda activate MapTRv2`（7.3 单测除外）。

### 顺序 A：环境自检（复现任何验证前先跑）

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python -c 'import torch,mmcv; print(torch.__version__, torch.cuda.is_available(), mmcv.__version__)' && ls -lh /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth"
```
预期 `1.9.1+cu111 True 1.4.0` + 权重 463 MB。对应脚本：`wsl_final_verify.sh`（🗄 一次性历史）。

### 顺序 B：数据集制作验证

```bash
# B1 基线 242 帧 pkl（首次）
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_mini_infos.py"

# B2 铺数据符号链接（首次）
wsl -d UniAD bash -lc "bash /home/wayne/maptr2_work/scripts/link_mini_data.sh"

# B3 换一批帧（任选其一，均实测通过）
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_custom_infos.py --preset all404"
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_custom_infos.py --nframes 60 --tag sample60"
```
判据：`full infos: 28130 -> mini-matching: 242`、`cam paths 60 miss: 0`、`WROTE ... 404/60 frames`。

### 顺序 C：mini 端到端推理验证（手册 7.0）

```bash
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && bash /home/wayne/maptr2_work/scripts/wsl_run_mini_inference2.sh"
```
判据：`dets=50` + divider/ped/boundary 分布；若报 cuSOLVER 错，说明 `torch.inverse` CPU patch 未生效。

### 顺序 D：官方可视化验证（手册 7.1，mini 绕行）

```bash
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
python /home/wayne/maptr2_work/scripts/make_mini_vis_cfg.py
python /home/wayne/maptr2_work/scripts/runpy_vis_with_inverse_patch.py \
  tools/maptrv2/nusc_vis_pred.py \
  projects/configs/maptrv2/maptrv2_nusc_r50_24ep_mini_vis.py \
  /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --show-dir /home/wayne/maptr2_work/outputs/vis_pred_mini --score-thresh 0.3
python tools/maptr/generate_video.py /home/wayne/maptr2_work/outputs/vis_pred_mini --video-name demo_mini
```
判据：`vis_pred_mini/` 有 `PRED_MAP_plot.png`（蓝车道线/红边界/橙人行横道）+ `demo_mini.mp4`。
**必须从仓库根运行**（`projects` import 依赖 cwd）。

### 顺序 E：AR 可视化验证（手册 7.2，主交付）

```bash
# E1 冒烟（5 帧，先验效果）
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py \
  --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl \
  --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 \
  --out /home/wayne/maptr2_work/outputs/demo_ar_smoke.mp4 \
  --max-frames 5 --score-thresh 0.3 --fps 10 --label

# E2 全量 242 帧（约 60 s）
python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py \
  --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl \
  --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 \
  --out /home/wayne/maptr2_work/outputs/demo_ar.mp4 \
  --score-thresh 0.3 --fps 10 --label

# E3 抽帧目视确认
wsl -d UniAD bash -lc "ffmpeg -y -loglevel error -ss 6 -i /home/wayne/maptr2_work/outputs/demo_ar.mp4 -frames:v 1 /home/wayne/maptr2_work/outputs/ar_check.jpg && cp /home/wayne/maptr2_work/outputs/ar_check.jpg /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/ar_check.jpg"
```

**E-变体 1：只用前视摄像头**（`--front-only`，自动建单相机 pkl + patch squeeze bug）
```bash
python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py \
  --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl \
  --input-video /home/wayne/maptr2_work/inputs/cam_front_mini.mp4 \
  --out /home/wayne/maptr2_work/outputs/demo_ar_front.mp4 \
  --front-only --score-thresh 0.3 --fps 10 --label
```

**E-变体 2：换一批帧**（把 B3 产物传进去，视频自动对齐生成）
```bash
python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py \
  --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_sample60.pkl \
  --input-video /home/wayne/maptr2_work/inputs/cam_front_sample60.mp4 \
  --out /home/wayne/maptr2_work/outputs/demo_ar_sample60.mp4 \
  --score-thresh 0.3 --fps 10 --label
```

判据：日志 `DONE: N frames, avg M projected dets/frame`；抽帧见彩色线沿路面纵向贴合车道线/路缘，无悬空、无横置。

### 顺序 F：后处理单测验证（手册 7.3）

```bash
wsl -d UniAD bash -lc "cd /home/wayne/maptr2_work/tests && /home/wayne/miniconda3/bin/python maptr2_unit_test.py"
```
判据：`5 passed, 0 failed, 5 total`（2026-12-09 已补独立 runner，见 §6）。
Win-GitBash 一键：`MSYS2_ARG_CONV_EXCL='*' MSYS_NO_PATHCONV=1 wsl.exe -d UniAD -- bash /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/wsl_run_tests.sh`。

### 顺序 G：C++ 后处理验证（手册 8.4）

```bash
wsl -d UniAD bash -lc "cd /home/wayne/maptr2_work/cpp_postprocess && cmake -S . -B build && cmake --build build && ./build/maptr2_pp"
```
判据：4 段演示输出 `world (10,25)/(10,30)`、`collinear 4 pts -> 2 pts`、`acc=0.56 / std_pos=0.26`、
`track count after miss+reappear = 1`。

### 顺序 H：模型输出内容解析验证（部署手册 1.2）

```bash
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
python /home/wayne/maptr2_work/deploy/dump_model_output.py \
  --config /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \
  --checkpoint /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \
  --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl \
  --out /home/wayne/maptr2_work/outputs/dump_frame0.json --frame 0 --score-thresh 0.3
```
判据：JSON 中 `num_raw: 50`、`num_kept: 10`、含 label/score/pts_bev/pts_world。

### 顺序 I：部署链路（🧪 待实机，不能在本机完成）

```bash
# I1 ONNX 导出（本机需先 pip install onnx==1.12 onnxruntime==1.15）
python /home/wayne/maptr2_work/deploy/export_onnx.py --config ... --checkpoint ... --out /home/wayne/maptr2_work/outputs/maptrv2.onnx --opset 13
# I2 Orin 上 trtexec 构 engine（sm_87 本地构建，不能从 sm_89 拷）
# I3 Orin 回传数据后，开发机离线 AR
python /home/wayne/maptr2_work/deploy/ar_validate_offline.py --record-dir /home/wayne/maptr2_work/records/orin_run1 --out /home/wayne/maptr2_work/outputs/demo_ar_orin.mp4 --score-thresh 0.3 --fps 10 --label
```
**边界**：本机 RTX 4080 = sm_89、无 onnx/onnxruntime/tensorrt/trtexec；Orin = sm_87。
`MapTRv2_部署操作手册.md` 第 6 章把这些明确列为未完成项，未包装成已交付成果。

### 顺序 J：自定义（非 nuScenes）视频接入（手册 `MapTRv2_自定义视频接入与推理配置.md`）

```bash
# J1 导出标定模板 + 复制 5 帧自验证夹具 + 生成 6 路 / 单前视 pkl
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python /home/wayne/maptr2_work/scripts/build_custom_video_infos.py --export-calib --mode 6cam --nframes 5 --mini-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl --frames-root /home/wayne/maptr2_work/inputs/custom_smoke/frames --calib /home/wayne/maptr2_work/inputs/custom_smoke/calib.json --fps 10 && python /home/wayne/maptr2_work/scripts/build_custom_video_infos.py --mode 6cam --frames-root /home/wayne/maptr2_work/inputs/custom_smoke/frames --calib /home/wayne/maptr2_work/inputs/custom_smoke/calib.json --out /home/wayne/maptr2_work/data/nuscenes/custom_smoke_infos.pkl && python /home/wayne/maptr2_work/scripts/build_custom_video_infos.py --mode front --frames-root /home/wayne/maptr2_work/inputs/custom_smoke/frames --calib /home/wayne/maptr2_work/inputs/custom_smoke/calib.json --out /home/wayne/maptr2_work/data/nuscenes/custom_smoke_front.pkl"

# J2 等价性冒烟（6 路 8.4 / 单前视 5.4 投影每帧）
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/third_party/MapTR && export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR && python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py --info-pkl /home/wayne/maptr2_work/data/nuscenes/custom_smoke_infos.pkl --input-video /home/wayne/maptr2_work/inputs/custom_smoke/cam_front.mp4 --out /home/wayne/maptr2_work/outputs/custom_smoke_ar.mp4 --max-frames 5 --score-thresh 0.3 --fps 10 --label && python /home/wayne/maptr2_work/demo/maptr2_ar_demo.py --info-pkl /home/wayne/maptr2_work/data/nuscenes/custom_smoke_front.pkl --input-video /home/wayne/maptr2_work/inputs/custom_smoke/cam_front_only.mp4 --out /home/wayne/maptr2_work/outputs/custom_smoke_ar_front.mp4 --front-only --max-frames 5 --score-thresh 0.3 --fps 10 --label"
```

判据：`WROTE ... : 5 frames`、`avg 8.4`（6 路）/ `avg 5.4`（单前视）。
J3 换自采视频：按新手册 §4 / §5 拆帧 → 写 `calib.json` → 生成 pkl → 加 `--video-as-background` 跑 AR（🧪 待用户提供视频与真实标定）。

**边界**：权重是 nuScenes 6 相机训练的，自采视频为分布外输入；无真实标定则 AR 投影必然错位，只保证链路跑通。

### 顺序 K：车道线端到端设计链复核（手册 `MapTRv2_车道线端到端软件设计文档（静态与动态）.md` §4）

```bash
# K1 资产与契约自检（pkl 帧数 / 6 相机顺序 / 权重 734 tensors / epoch=24）
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && python -c 'import pickle,torch; d=pickle.load(open(\"/home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl\",\"rb\")); print(len(d[\"infos\"]), list(d[\"infos\"][0][\"cams\"].keys())); ck=torch.load(\"/home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth\",map_location=\"cpu\"); print(len(ck[\"state_dict\"]), ck[\"meta\"][\"epoch\"])'"

# K2 单帧张量 dump（验证 head/coder/pred2result 的 shape 与数值基准）
wsl -d UniAD bash -lc "source /home/wayne/miniconda3/etc/profile.d/conda.sh && conda activate MapTRv2 && cd /home/wayne/maptr2_work/third_party/MapTR && export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR && python /home/wayne/maptr2_work/deploy/dump_model_output.py --config /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py --checkpoint /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth --info-pkl /home/wayne/maptr2_work/data/nuscenes/nuscenes_map_infos_temporal_mini.pkl --out /home/wayne/maptr2_work/outputs/dump_frame0.json --frame 0 --score-thresh 0.3"
```

K3 5 帧 AR 冒烟 / K4 后处理单测 / K5 C++ 后处理 / K6 全量 AR，命令见新设计文档 §4。
K2 判据：`raw dets: 50, kept(>=0.30): 10`、`pts_3d_shape=[50,20,2]`。

**设计要点**：本链路 `queue_length=1`、`video_test_mode=False` → 纯单帧推理、无时序 BEV；
实测 242 帧 60.3 s ≈ 0.249 s/帧（4.0 fps），输出 mp4 @10 fps 只是播放速率。

---

## 5. 产物清单（非脚本，用于核对验证结果）

| 产物 | 路径（WSL） | 由哪个验证产生 |
|---|---|---|
| `nuscenes_map_infos_temporal_mini.pkl` | `data/nuscenes/`（2.5 MB / 242 帧） | B1 |
| `nuscenes_map_infos_custom.pkl` | `data/nuscenes/`（4.3 MB / 404 帧） | B3 all404 |
| `nuscenes_map_infos_sample60.pkl` | `data/nuscenes/`（660 KB / 60 帧） | B3 nframes |
| `nuscenes_map_infos_temporal_mini_front.pkl` | `data/nuscenes/`（1.9 MB / 单相机） | `--front-only` |
| `cam_front_mini.mp4` | `inputs/`（37 MB / 242 帧对齐视频） | E（脚本自动生成） |
| `demo_ar.mp4` | `outputs/`（42 MB / 242 帧 AR） | E2 |
| `demo_ar_front.mp4` | `outputs/` | E-变体 1 |
| `custom_smoke_infos.pkl` / `custom_smoke_front.pkl` | `data/nuscenes/`（5 帧） | J1 |
| `custom_smoke_ar.mp4` / `custom_smoke_ar_front.mp4` | `outputs/`（5 帧） | J2 |
| `custom_smoke_ar_bkg.mp4` / `custom_smoke_ar_v2.mp4` | `outputs/` | `--video-as-background` / E1 默认路径回归 |
| `demo_mini.mp4` | `outputs/`（41 MB / 6 相机 + PRED BEV） | D |
| `demo_result.mp4` | `outputs/`（50 MB） | ❌ 弃用脚本产物，**无检测标注** |
| `dump_frame0.json` | `outputs/`（5.7 KB） | H |
| `vis_pred_mini/`（2179 文件） | `outputs/` | D |
| `cpp_postprocess/build/maptr2_pp` | 可执行文件 | G |

---

## 6. 本次整理发现并修复的问题

**7.3 单测"假通过"**：`maptr2_unit_test.py` 原为 pytest 风格函数定义，
手册命令 `python maptr2_unit_test.py` 只定义函数、不执行任何断言，退出码 0 是假通过
（且环境未装 pytest）。2026-12-09 复核时已补 `if __name__ == "__main__"` 独立 runner，
现在实跑输出 `5 passed, 0 failed, 5 total`，失败会返回非 0。
Windows 源与 WSL `~/maptr2_work/tests/` 均已同步；`MapTRv2_操作手册.md` 7.3 节已补注说明。
仍可用 `python -m pytest -q maptr2_unit_test.py`（需另装 pytest）。

**其余复验结论（2026-12-09 17:xx 本次）**：
- C++ `./build/maptr2_pp` 4 段演示全部输出符合预期 ✅
- `outputs/dump_frame0.json` 存在且 `num_raw: 50` ✅
- 九份手册 + 本文均已同步 WSL `docs/`
- **2026-12-12 新增（车道线端到端软件设计文档）**：核对 config / detector / encoder / head / coder / pipeline 源码，实测 `img_shape=(480,800,3)`、`sx=2.0, sy=1.875`、权重 734 tensors（backbone 318 / neck 4 / head 412）、frame0 首条 divider 数值链；新增文档 `MapTRv2_车道线端到端软件设计文档（静态与动态）.md` 并同步 WSL `docs/`；新发现设计不一致 **D-01**：Python 参考后处理未做 `(m1,-m0)` 轴变换（已在文档标注修复方案，未擅改已验证脚本）
- **2026-12-12 新增（AR 原理与后处理接口）**：核对 `MapTRv2Head` / `MapTRNMSFreeCoder` 源码，确认 `num_classes=3`（divider/ped_crossing/boundary）、`num_pts_per_vec=20`、`max_num=50`、反归一化公式；明确「自由驾驶空间/导流线/centerline」不在输出契约内；新增文档 `MapTRv2_AR可视化原理与后处理数据接口详解.md` 并同步 WSL `docs/`
- **2026-12-09 18:xx 新增（自定义视频接入）**：`build_custom_video_infos.py` 实跑生成 6 路 / 单前视 pkl；AR demo 新增 `--video-as-background`；等价性冒烟 6 路 8.4 / 单前视 5.4 投影每帧，与原 mini pkl 一致，E1 默认路径未回归；新文档 `MapTRv2_自定义视频接入与推理配置.md` 已同步 WSL `docs/`

---

## 7. 状态汇总

| 验证类别 | 状态 | 操作顺序 |
|---|---|---|
| 独立环境 / 依赖 / GKT 算子 / 模型构建 | ✅ 已完成（一次性） | A |
| 权重完整性 / 加载进模型 | ✅ | 手册第 6 节 + `wsl_verify_ckpt.sh` / `wsl_load_ckpt_model.sh` |
| 数据集制作（242 / 404 / 自定义 / 单相机） | ✅ | B |
| mini 端到端推理 | ✅ | C |
| 官方可视化 + BEV 视频 | ✅ | D |
| AR 前视投影（6 相机 / 单前视 / 换批帧） | ✅ | E（+变体 1/2） |
| 自定义（非 nuScenes）视频接入：字段清单 / 6 路 / 单前视 / 视频作底图 | ✅ 等价性夹具已验证；真实自采视频待实机 | J |
| AR 原理梳理与后处理供数契约（L0/L1/L2、车道线/道路边界/自由驾驶空间） | ✅ 文档完成；L0-b 反归一化 / FreeSpaceBuilder / Orin 实机待实现 | 本文 §6 |
| 车道线端到端静态/动态设计（模块清单、张量流、时序、权重分布、方程扩展） | ✅ 文档完成；发现 D-01 轴变换不一致、`LaneCurveFitter` 待实现 | 新设计文档 §4 验证链 V1~V6 |
| 后处理单测 | ✅（本次修复 runner） | F |
| C++ 后处理（解析/KF/ID 分配/跟踪） | ✅ | G |
| 模型输出内容解析 JSON | ✅ | H |
| ONNX 导出 / TensorRT engine / Orin 部署 / 规控接口 / Orin AR | 🧪 **待实机** | I |
| Git 上传 GitHub（脱敏 + 大文件排除 + API 兜底 + 历史对齐） | ✅ 文件 blob SHA 逐项一致；PAT 不落盘 | Git 手册 §2/§3 |
| MapTRv2 源码副本纳入仓库（`third_party/MapTR/`，913 文件 / 14 MB） | ✅ 已入库；编译产物裁剪，按依赖手册重建 | 依赖手册 §4~§5 |
| `maptr2_demo_video.py` / `demo_result.mp4` | ❌ 弃用 | — |
