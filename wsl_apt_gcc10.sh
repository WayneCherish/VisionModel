#!/usr/bin/env bash
LOG=/home/wayne/maptr2_work/scripts/apt_gcc10.log
exec > >(tee -a "$LOG") 2>&1
echo "=== apt install gcc-10 g++-10 as root ==="
apt-get update -qq 2>&1 | tail -3
DEBIAN_FRONTEND=noninteractive apt-get install -y gcc-10 g++-10 2>&1 | tail -12
echo "=== verify ==="
gcc-10 --version 2>&1 | head -1
g++-10 --version 2>&1 | head -1
echo "=== DONE ==="
