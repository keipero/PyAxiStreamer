"""小室らの格子（Nz × Nr = 1792 × 256）を再現した面座標の .npz を作る。

    python benchmarks/komuro/make_komuro_grid.py 出力.npz [--gap m --height m --radius m --nz N]

既定は論文の格子。--gap などを変えると、電極近くと中央のセル幅は同じまま、ギャップ・高さ・半径・
軸方向セル数だけを変えた格子を作る（短いギャップでの試験用）。

Komuro et al 2026 (J. Phys. D 59 375202) は「ギャップ 13 mm、256（径）× 1792（軸）の不等間隔格子」
とだけ書き、刻みの分布は Komuro et al 2012 (J. Phys. D 45 265201) の同じ格子数の説明に従う:
高さ 18 mm・半径 8 mm、軸方向は陽極（針先）と陰極（平板）の近くで 1 µm、ギャップ中央で 10 µm、
径方向は 2.5 µm から 200 µm。分布の細部は書かれていないので、次の形で埋める。

- 軸方向（z = 0 が平板、z = 13 mm が針先）: 平板から 1 µm → 10 µm へ等比で広げ、中央は 10 µm、
  針先へ向けて 10 µm → 1 µm へ等比で縮める。ギャップの長さがちょうど 13 mm になるよう全体を
  わずかに伸縮する。針先より上（高さ 18 mm まで）は針先のセル幅から等比で広げる。
- 径方向: 軸から 2.5 µm の等間隔、その外を比 RADIAL_RATIO で 200 µm まで広げ、以後 200 µm。
  半径が 8 mm に最も近くなる等間隔セル数を選ぶ。
"""
import argparse

import numpy as np

GAP, HEIGHT, RADIUS = 13e-3, 18e-3, 8e-3
NZ, NR = 1792, 256
DZ_MIN, DZ_GAP = 1e-6, 10e-6
DR_MIN, DR_MAX = 2.5e-6, 200e-6
AXIAL_CELLS_TRANSITION = 116      # 1 µm → 10 µm に使うセル数（比 10^(1/116) ≈ 1.02）
RADIAL_RATIO = 1.04


def axial_widths(GAP=GAP, HEIGHT=HEIGHT, NZ=NZ):
    q = (DZ_GAP/DZ_MIN)**(1/AXIAL_CELLS_TRANSITION)
    ramp = DZ_MIN*q**np.arange(AXIAL_CELLS_TRANSITION)
    middle = int(round((GAP - 2*ramp.sum())/DZ_GAP))
    gap = np.concatenate((ramp, np.full(middle, DZ_GAP), ramp[::-1]))
    gap *= GAP/gap.sum()
    above = NZ - gap.size
    if above <= 0:
        raise ValueError("too many cells in the gap")
    lo, hi = 1., 2.
    for _ in range(200):          # 針先より上の比を二分法で決める
        ratio = .5*(lo + hi)
        length = gap[-1]*ratio*(ratio**above - 1)/(ratio - 1)
        lo, hi = (ratio, hi) if length < HEIGHT - GAP else (lo, ratio)
    return np.concatenate((gap, gap[-1]*ratio**np.arange(1, above + 1)))


def radial_widths(RADIUS=RADIUS):
    best = None
    for core in range(1, NR):
        stretch = np.minimum(DR_MIN*RADIAL_RATIO**np.arange(1, NR - core + 1), DR_MAX)
        widths = np.concatenate((np.full(core, DR_MIN), stretch))
        if best is None or abs(widths.sum() - RADIUS) < abs(best.sum() - RADIUS):
            best = widths
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--gap", type=float, default=GAP)
    parser.add_argument("--height", type=float, default=HEIGHT)
    parser.add_argument("--radius", type=float, default=RADIUS)
    parser.add_argument("--nz", type=int, default=NZ)
    args = parser.parse_args()
    GAP = args.gap
    dz, dr = axial_widths(args.gap, args.height, args.nz), radial_widths(args.radius)
    z_faces, r_faces = np.concatenate(([0.], np.cumsum(dz))), np.concatenate(([0.], np.cumsum(dr)))
    np.savez(args.output, r_faces=r_faces, z_faces=z_faces)
    tip = int(np.argmin(abs(z_faces - GAP)))
    print(f"axial: {dz.size} cells, height {z_faces[-1]*1e3:.3f} mm, tip face {tip} at {z_faces[tip]*1e3:.6f} mm,"
          f" dz min {dz.min()*1e6:.3f} um, gap max {dz[:tip].max()*1e6:.2f} um, top {dz[-1]*1e6:.1f} um")
    core = int(np.sum(dr == DR_MIN))
    print(f"radial: {dr.size} cells, radius {r_faces[-1]*1e3:.3f} mm, {core} cells of {DR_MIN*1e6} um"
          f" (to r = {core*DR_MIN*1e3:.3f} mm), dr = 10 um at r = {np.interp(10e-6, dr, r_faces[:-1])*1e3:.2f} mm,"
          f" 50 um at r = {np.interp(50e-6, dr, r_faces[:-1])*1e3:.2f} mm")
    print(f"delta (smallest width) = {min(dz.min(), dr.min()):.9e} m")
