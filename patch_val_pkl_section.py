# -*- coding: utf-8 -*-
p = "C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/MapTRv2_操作手册.md"
with open(p, "r", encoding="utf-8") as f:
    s = f.read()

old = """**实测启动结果（路径已验证全通）**：从仓库根执行修正命令后，依次通过「路径解析 → plugin 导入 `projects.mmdet3d_plugin` → 配置加载 → `cfg.dump` 保存」，最终停在：

```
FileNotFoundError: ... 'data/nuscenes/nuscenes_map_infos_temporal_val.pkl'
```

即卡在 **trainval 数据前提**（非路径问题），与本节开头「适用前提」一致。补全 trainval + map expansion 后即可继续。"""

new = """#### `nuscenes_map_infos_temporal_val.pkl` 缺失：影响哪些验证？（2026-12-09 实测厘清）

从仓库根执行上面的命令，路径/plugin/配置/`cfg.dump` 全通过，最终停在：

```
FileNotFoundError: ... 'data/nuscenes/nuscenes_map_infos_temporal_val.pkl'
```

**这个 pkl 只是「val 集（6019 帧）的 info 文件」，不是模型依赖，也不是权重问题。** 它只影响「用官方 val 配置跑可视化/评估」这一条路，不影响其它验证。影响矩阵：

| 验证项 | 是否受 val pkl 影响 | 说明 |
|---|---|---|
| 7.0 mini 端到端推理（出检测结果） | ❌ 不受 | 用自建 mini pkl（242 帧），已跑通 |
| 7.1 官方可视化（用默认 config） | ✅ 受影响 | 默认 config 的 `data.test.ann_file` 指向 val pkl |
| 7.1 官方可视化（用 mini config） | ❌ 不受 | 见下方绕行方案，已实测出图 |
| 7.2 视频 demo / 7.3 后处理单测 | ❌ 不受 | 纯脚本、numpy，不读 pkl |
| 后处理算法 / Orin 接口对接 | ❌ 不受 | 只消费检测张量（`scores_3d` 等） |
| 官方 mAP 评估（`dist_test_map.sh`） | ✅ 受影响 | 需 val pkl + map_ann_file（完整 trainval） |
| 正式训练 | ✅ 受影响 | 需 train pkl（已有 399 MB）+ trainval 图像 |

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
python /mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/runpy_vis_with_inverse_patch.py \\
  tools/maptrv2/nusc_vis_pred.py \\
  projects/configs/maptrv2/maptrv2_nusc_r50_24ep_mini_vis.py \\
  /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \\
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

**结论**：val pkl 缺失**不阻塞任何当前验证**。要做官方 mAP 评估或正式训练时，才需要按第 5 节下载 v1.0-trainval + map expansion。"""

if old not in s:
    raise SystemExit("anchor not found")
s = s.replace(old, new)
with open(p, "w", encoding="utf-8") as f:
    f.write(s)
print("patched, new size", len(s))
