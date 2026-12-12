#!/usr/bin/env bash
# 测试从 WSL 经 Windows 主机代理访问 Google Drive
HOSTIP=$(grep nameserver /etc/resolv.conf | head -1 | awk '{print $2}')
FID=1AmQ3fT-J-MM4B8kh_9Gm2G5guM92Agww
URL="https://drive.google.com/uc?export=download&id=$FID"
echo "=== HOSTIP=$HOSTIP ==="
echo "=== direct ==="
curl -s -o /dev/null -w "direct -> HTTP %{http_code}\n" --max-time 12 "$URL"
echo "=== proxy via host IP ==="
for p in 57642 7897 7890; do
  curl -s -o /dev/null -w "http://$HOSTIP:$p -> HTTP %{http_code}\n" --max-time 12 -x "http://$HOSTIP:$p" "$URL"
done
echo "=== proxy via 127.0.0.1 (WSL local, usually no) ==="
for p in 57642 7897; do
  curl -s -o /dev/null -w "http://127.0.0.1:$p -> HTTP %{http_code}\n" --max-time 8 -x "http://127.0.0.1:$p" "$URL"
done
echo "=== DONE ==="
