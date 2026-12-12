#!/usr/bin/env bash
set -e
ROOT=/home/wayne/maptr2_work
mkdir -p "$ROOT"/{third_party,ckpts,data,demo,outputs,docs,tests,scripts}
cd "$ROOT/third_party"
if [ ! -d MapTR/.git ]; then
  git clone --depth 1 https://github.com/hustvl/MapTR.git MapTR 2>&1 | tail -5
else
  echo "MapTR repo already exists"
fi
echo "=== repo top ==="
ls -lah MapTR | head -40
echo "=== key config files ==="
find MapTR -maxdepth 3 -type f \( -name "*.py" -o -name "README.md" -o -name "requirements*" \) | head -60
echo "=== tree done ==="
