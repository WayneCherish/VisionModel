#!/usr/bin/env bash
SRC=/mnt/c/Users/Alienware/WorkBuddy/2026-12-06-08-11-30/MapTRv2_操作手册.md
DST=/home/wayne/maptr2_work/docs/MapTRv2_操作手册.md
cp -v "$SRC" "$DST"
echo "=== 手册关键路径一致性检查 ==="
for p in \
  build_mini_infos.py link_mini_data.sh wsl_run_mini_inference2.sh; do
  # 检查手册是否引用了错误路径（~/xxx.py 而非 ~/maptr2_work/scripts/xxx.py）
  if grep -q "~/ $p\|~/$p" "$SRC" 2>/dev/null; then
    bad=$(grep -n "~/$p" "$SRC" | grep -v "maptr2_work/scripts" | head -3)
    if [ -n "$bad" ]; then echo "[WARN] 错误路径引用 $p:"; echo "$bad"; fi
  fi
done
echo "=== 脚本存在性 ==="
for f in build_mini_infos.py link_mini_data.sh wsl_run_mini_inference2.sh; do
  ls -l "/home/wayne/maptr2_work/scripts/$f" >/dev/null 2>&1 && echo "[OK] $f" || echo "[MISS] $f"
done
echo "=== 差异分析章节 ==="
grep -c "实测差异分析与命令修正" "$SRC"
echo "=== DONE ==="
