# -*- coding: utf-8 -*-
"""按行锚点精确修改手册，规避全角空格导致的 Edit 匹配失败。"""
p = "C:/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/MapTRv2_操作手册.md"
with open(p, encoding="utf-8") as f:
    lines = f.readlines()

out = []
inserted = False
for line in lines:
    out.append(line)
    if (not inserted) and "后处理单元测试" in line and line.lstrip().startswith("|"):
        # 在该行之前插入 mini 推理验证结果
        out.append("| **mini 端到端推理**   | mini 242 帧 + 真实权重跑通：dets=50/帧，score 0.009~0.976，divider 27 / ped 1 / boundary 22 |\n")
        inserted = True

print("inserted:", inserted)
with open(p, "w", encoding="utf-8") as f:
    f.writelines(out)
print("lines:", len(out))
