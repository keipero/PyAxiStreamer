"""円柱電極（半球の先端）－平板の不等間隔格子の面座標 .npz を作る。

    python benchmarks/experiment/make_rod_grid.py 出力.npz [--gap m] [--above m] [--radius m]
        [--dz-tip m] [--dz-plate m] [--dz-gap m] [--dr-min m] [--r-core m] [--dr-max m] [--ratio q] [--tip-fine m]

Komuro 格子（benchmarks/komuro/make_komuro_grid.py）と同じ考え方で、
- 軸方向（z = 0 が平板、z = gap が先端）: 平板の dz-plate からギャップ中央の dz-gap へ比 q で広げ、
  先端へ向けて dz-tip まで比 q で縮める。ギャップがちょうど gap になるよう中央のセル数を選び、
  全体をわずかに伸縮する。先端より上（above の高さまで）は先端のセル幅から比 q で広げ、dz-above で頭打ち。
  tip-fine を与えると、先端から上の tip-fine の高さまでは dz-tip のまま広げない（先端の突起を解くため）。
- 径方向: 軸から r-core まで dr-min の等間隔、その外を比 q で dr-max まで広げ、以後 dr-max で radius まで。
既定はギャップ 29 mm、先端の上 6 mm、半径 40 mm、先端・平板 2.5 µm、中央 10 µm、先端より上は 200 µm まで、径方向 5 µm（1.5 mm まで）から 500 µm。
"""
import argparse

import numpy as np


def ramp(start, stop, ratio):
    """start から stop まで比 ratio で増えるセル幅（stop は含まない）。"""
    count = max(int(np.ceil(np.log(stop/start)/np.log(ratio))), 0)
    return start*ratio**np.arange(count)


def axial_widths(gap, above, dz_tip, dz_plate, dz_gap, ratio, dz_above, tip_fine=0.):
    low, high = ramp(dz_plate, dz_gap, ratio), ramp(dz_tip, dz_gap, ratio)[::-1]
    middle = int(round((gap - low.sum() - high.sum())/dz_gap))
    if middle < 0:
        raise ValueError("gap too short for the ramps")
    widths = np.concatenate((low, np.full(middle, dz_gap), high))
    widths *= gap/widths.sum()
    width = widths[-1]
    top = [width]*int(round(tip_fine/width))
    while sum(top) < above:
        width = min(width*ratio, dz_above)
        top.append(width)
    return np.concatenate((widths, top))


def radial_widths(radius, dr_min, r_core, dr_max, ratio):
    core = np.full(int(round(r_core/dr_min)), dr_min)
    widths = np.concatenate((core, ramp(dr_min*ratio, dr_max, ratio)))
    rest = max(int(np.ceil((radius - widths.sum())/dr_max)), 0)
    return np.concatenate((widths, np.full(rest, dr_max)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--gap", type=float, default=29e-3)
    parser.add_argument("--above", type=float, default=6e-3)
    parser.add_argument("--radius", type=float, default=40e-3)
    parser.add_argument("--dz-tip", type=float, default=2.5e-6)
    parser.add_argument("--dz-plate", type=float, default=2.5e-6)
    parser.add_argument("--dz-gap", type=float, default=10e-6)
    parser.add_argument("--dz-above", type=float, default=200e-6)
    parser.add_argument("--dr-min", type=float, default=5e-6)
    parser.add_argument("--r-core", type=float, default=1.5e-3)
    parser.add_argument("--dr-max", type=float, default=500e-6)
    parser.add_argument("--ratio", type=float, default=1.03)
    parser.add_argument("--tip-fine", type=float, default=0.)
    a = parser.parse_args()
    dz = axial_widths(a.gap, a.above, a.dz_tip, a.dz_plate, a.dz_gap, a.ratio, a.dz_above, a.tip_fine)
    dr = radial_widths(a.radius, a.dr_min, a.r_core, a.dr_max, a.ratio)
    z_faces, r_faces = np.concatenate(([0.], np.cumsum(dz))), np.concatenate(([0.], np.cumsum(dr)))
    np.savez(a.output, r_faces=r_faces, z_faces=z_faces)
    tip = int(np.argmin(abs(z_faces - a.gap)))
    print(f"nz = {dz.size}: height {z_faces[-1]*1e3:.3f} mm, tip face {tip} at {z_faces[tip]*1e3:.6f} mm, "
          f"dz {dz.min()*1e6:.2f}-{dz.max()*1e6:.2f} um")
    print(f"nr = {dr.size}: radius {r_faces[-1]*1e3:.3f} mm, dr {dr.min()*1e6:.2f}-{dr.max()*1e6:.1f} um, "
          f"{dr.size*dz.size/1e6:.2f} M cells")
    print(f"delta = {min(dz.min(), dr.min()):.9e}")


if __name__ == "__main__":
    main()
