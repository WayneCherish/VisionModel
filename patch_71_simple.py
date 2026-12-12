# -*- coding: utf-8 -*-
p = "C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/MapTRv2_操作手册.md"
with open(p, "r", encoding="utf-8") as f:
    lines = f.readlines()

# 找到 7.1 章节起点与 "另一个必装兼容项" 之间的范围
start = next(i for i, l in enumerate(lines) if l.startswith("#### ⚠️ 关键：脚本所在目录"))
end = next(i for i, l in enumerate(lines) if "另一个必装兼容项" in l)
print("replace lines", start, "..", end - 1)

new = """#### 唯一执行命令（照抄即可，无变量、无二选一）

脚本在 `tools/maptrv2/` 子目录，但**必须在仓库根运行**（脚本写死 `from projects.mmdet3d_plugin...`，`projects/` 包只在仓库根）。下面这一套命令**全部用字面绝对路径**，不依赖 `$PWD`、不依赖你当前在哪个目录，**从任何目录原样复制执行都对**：

```bash
conda activate MapTRv2
cd /home/wayne/maptr2_work/third_party/MapTR
export PYTHONPATH=/home/wayne/maptr2_work/third_party/MapTR
python tools/maptrv2/nusc_vis_pred.py \\
  /home/wayne/maptr2_work/third_party/MapTR/projects/configs/maptrv2/maptrv2_nusc_r50_24ep.py \\
  /home/wayne/maptr2_work/ckpts/maptrv2_nusc_r50_24ep.pth \\
  --show-dir /home/wayne/maptr2_work/outputs/vis_pred \\
  --score-thresh 0.3
```

- 前三行 preparation（activate / cd / export）按顺序执行，第 4 行才是推理。
- `PYTHONPATH` 直接写死仓库根路径，**不要用 `$PWD`**——你当时正站在 `tools/maptrv2/`，`export PYTHONPATH="$PWD:$PYTHONPATH"` 会把错目录加进去。
- 参数顺序（脚本 `parse_args()`）：位置参数 ① config、② checkpoint；可选 `--score-thresh`（默认 0.4）、`--show-dir`、`--show-cam`、`--gt-format`。
- `--show-dir` 无需预先创建（脚本第 148 行 `mmcv.mkdir_or_exist()` 自动建）。

> **shell 基础**：查看变量值要写 `echo $REPO`（带 `$`）；写 `echo REPO` 只会打印字面文字 `REPO`，不代表变量没设置。本套命令已不含变量，无需再验证。

2026年12月9日（用户实测：曾在此目录用变量方式，因 `$PWD` 指向子目录 + `echo` 漏写 `$` 造成困惑；已用上面无变量版取代）

```
(MapTRv2) wayne@Wayne-Alienware:~/maptr2_work/third_party/MapTR/tools/maptrv2$ echo REPO
REPO                          ← 漏写 $，只打印字面量，并非变量未设置
(MapTRv2) .../tools/maptrv2$ echo PYTHONPATH
PYTHONPATH                    ← 同上
(MapTRv2) .../tools/maptrv2$ export PYTHONPATH="$PWD:$PYTHONPATH"
                              ← 此时 $PWD 是 tools/maptrv2（错目录），故弃用 $PWD 写法
```

"""
lines[start:end] = [new]
with open(p, "w", encoding="utf-8") as f:
    f.writelines(lines)
print("done, new size", sum(len(l) for l in lines))
