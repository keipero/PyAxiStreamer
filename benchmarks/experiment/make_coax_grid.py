"""同軸円筒（electrode_shape="coaxial"）の格子の面座標 .npz を作る。

    python benchmarks/experiment/make_coax_grid.py 出力.npz [--wire m] [--outer m] [--dr m] [--nz n] [--dz m]

半径方向は線の表面 r = wire にちょうど面を置き、そこから外側の円筒 r = outer まで dr の等間隔
（outer - wire が dr の整数倍でなければ、全体をわずかに伸縮する）。線の内部（金属）は表面へ向けて
半分ずつ細くなるセルで埋める。軸方向は dz の等間隔 nz セル（上下端は鏡映なので、線にそって
一様な放電なら nz は小さくてよい）。
"""
import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--wire", type=float, default=1e-3)
    parser.add_argument("--outer", type=float, default=30e-3)
    parser.add_argument("--dr", type=float, default=10e-6)
    parser.add_argument("--nz", type=int, default=4)
    parser.add_argument("--dz", type=float, default=10e-6)
    a = parser.parse_args()
    count = int(round((a.outer - a.wire)/a.dr))
    gas = a.wire + (a.outer - a.wire)*np.arange(count + 1)/count
    # 線の内部: 0, wire/2, 3 wire/4, ... と表面へ半分ずつ近づき、表面の手前は dr 程度にする。
    metal, gap = [0.], a.wire
    while gap > 2*a.dr:
        gap /= 2
        metal.append(a.wire - gap)
    r_faces = np.concatenate((metal, gas))
    z_faces = a.dz*np.arange(a.nz + 1)
    np.savez(a.output, r_faces=r_faces, z_faces=z_faces)
    dr = np.diff(r_faces)
    print(f"nr = {dr.size} ({len(metal)} in the wire), radius {r_faces[-1]*1e3:.3f} mm, "
          f"dr {dr[len(metal):].min()*1e6:.3f} um outside the wire")
    print(f"nz = {a.nz}, height {z_faces[-1]*1e6:.1f} um")
    print(f"delta = {min(dr.min(), a.dz):.9e}")


if __name__ == "__main__":
    main()
