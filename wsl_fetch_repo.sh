#!/usr/bin/env bash
ROOT=/home/wayne/maptr2_work
cd "$ROOT/third_party" || exit 1
echo "=== try codeload tarball (maptrv2 branch) ==="
curl -L --retry 3 --retry-delay 2 --max-time 180 \
  -o maptrv2.tar.gz \
  https://codeload.github.com/hustvl/MapTR/tar.gz/refs/heads/maptrv2 2>&1 | tail -5
ls -lah maptrv2.tar.gz
file maptrv2.tar.gz
echo "=== extract ==="
tar -xzf maptrv2.tar.gz 2>&1 | head -5
ls -d MapTR-maptrv2 2>/dev/null && mv MapTR-maptrv2 MapTR
ls -lah MapTR | head -30
echo "=== done ==="
