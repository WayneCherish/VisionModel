#!/usr/bin/env bash
D=/home/wayne/maptr2_work/data/infos
mkdir -p "$D"
cd "$D" || exit 1
echo "=== download MapTRv2 annotation pkl (small) ==="
for f in nuscenes_map_infos_temporal_train.pkl nuscenes_map_infos_temporal_val.pkl; do
  if [ ! -f "$f" ]; then
    curl -L --retry 3 --max-time 300 -o "$f" \
      "https://github.com/hustvl/MapTR/releases/download/dataset_annotation/$f" 2>&1 | tail -2
  fi
  ls -lah "$f" 2>/dev/null
done
echo "=== nuscenes-map expansion (vector maps, needed by MapTR) ==="
echo "Maps require https://www.nuscenes.org/nuscenes#download (login)."
echo "Current maps dir has only raster PNGs, no geojson. See manual."
