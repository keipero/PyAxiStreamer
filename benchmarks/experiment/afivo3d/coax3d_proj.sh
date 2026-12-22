#!/bin/bash
# 3 次元の結果を、線の向き（z）に積分した電子密度（x-y 面）と、x-z 面の断面（y = 中心）の npz にする
T=~/afivo-streamer/afivo/tools/plot_raw_data.py
P=~/venvs/afivo/bin/python
OUT=${OUT:-./coax3d_npz}
mkdir -p $OUT
cd /tmp
for k in "$@"; do
  f=$(printf ~/coax3d/out/coax3d_51kV_%06d.silo $k)
  $P $T "$f" -variable e -project_dims 2 -r_min 2e-3 2e-3 -r_max 62e-3 62e-3 -min_pixels 480 -save_npz $OUT/ez_$k.npz -q && echo "$k proj ok"
done
# 横から：x に積分（y-z 面）
for k in "$@"; do
  f=$(printf ~/coax3d/out/coax3d_51kV_%06d.silo $k)
  $P $T "$f" -variable e -project_dims 0 -r_min 22e-3 0 -r_max 42e-3 8e-3 -min_pixels 320 -save_npz $OUT/ex_$k.npz -q && echo "$k side ok"
done
