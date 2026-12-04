"""Numbaカーネルと独立に、座標から直接組み立てる円筒MUSCL移流拡散の参照実装（低速）。

格子クラスの面配列・距離配列を使わず、面座標だけから体積・面積・距離を計算する。
"""
import numpy as np


def reference_step(r_faces, z_faces, gas, density, vr, vz, diffusion, dt):
    """1回の陽的更新後の密度と、外向き流出数（2π込み）の合計を返す。

    vr: (nr+1, nz)、vz: (nr, nz+1) の面速度。diffusion: (nr, nz) の中心D。
    気体間は調和平均D、気体－非気体・外端は気体側Dと半セル距離の吸収、軸は面積0。
    """
    nr, nz = gas.shape
    dr, dz = np.diff(r_faces), np.diff(z_faces)
    rc, zc = .5*(r_faces[:-1] + r_faces[1:]), .5*(z_faces[:-1] + z_faces[1:])
    volume = .5*(r_faces[1:, None]**2 - r_faces[:-1, None]**2)*dz[None, :]
    new = density.copy()
    lost = 0.

    def is_gas(i, j):
        return 0 <= i < nr and 0 <= j < nz and gas[i, j]

    def reconstruct(donor, other, upwind, positions, values, width, flow_speed, axis_cell):
        """donor中心から面への外挿値（流れ方向の勾配をMC制限）。"""
        # 流れ方向に沿った微分: 風上→donor→otherの順に並ぶ。
        xd, xo = positions[donor], positions[other]
        down = (values[other] - values[donor])/abs(xo - xd)
        if upwind is not None:
            xu = positions[upwind]
            up = (values[donor] - values[upwind])/abs(xd - xu)
            central = (values[other] - values[upwind])/abs(xo - xu)
            slope = 0.
            if up*down > 0.:
                slope = np.sign(up)*min(2*abs(up), 2*abs(down), abs(central))
        else:
            slope = down
            if axis_cell:
                slope *= 2*rc[0]/(rc[0] + rc[1])
        face = values[donor] + slope*(.5*width - .5*dt*abs(flow_speed))
        return min(max(face, 0.), 2.*values[donor])

    # 半径面
    for j in range(nz):
        for i in range(1, nr + 1):
            area = r_faces[i]*dz[j]
            left, right = is_gas(i - 1, j), is_gas(i, j)
            v = vr[i, j]
            if left and right:
                dist = rc[i] - rc[i - 1]
                d_face = 2*diffusion[i-1, j]*diffusion[i, j]/(diffusion[i-1, j] + diffusion[i, j]) \
                    if diffusion[i-1, j] + diffusion[i, j] > 0 else 0.
                f = -d_face*area*(density[i, j] - density[i-1, j])/dist
                if v != 0.:
                    if v > 0:
                        donor, other, up = i - 1, i, i - 2
                    else:
                        donor, other, up = i, i - 1, i + 1
                    centered = is_gas(donor - 1, j) and is_gas(donor + 1, j)
                    col = density[:, j]
                    face = reconstruct(donor, other, up if centered else None, rc, col,
                                       dr[donor], v, (not centered) and donor == 0)
                    f += v*area*face
                new[i-1, j] -= dt*f/volume[i-1, j]
                new[i, j] += dt*f/volume[i, j]
            elif left or right:
                cell = (i - 1, j) if left else (i, j)
                outward = v if left else -v
                rate = area*max(outward, 0.) + diffusion[cell]*area/(.5*dr[cell[0]])
                new[cell] -= dt*rate*density[cell]/volume[cell]
                lost += 2*np.pi*dt*rate*density[cell]
    # 軸方向面
    for i in range(nr):
        area = rc[i]*dr[i]
        for j in range(nz + 1):
            low, high = is_gas(i, j - 1), is_gas(i, j)
            v = vz[i, j]
            if low and high:
                dist = zc[j] - zc[j - 1]
                s = diffusion[i, j-1] + diffusion[i, j]
                d_face = 2*diffusion[i, j-1]*diffusion[i, j]/s if s > 0 else 0.
                f = -d_face*area*(density[i, j] - density[i, j-1])/dist
                if v != 0.:
                    if v > 0:
                        donor, other, up = j - 1, j, j - 2
                    else:
                        donor, other, up = j, j - 1, j + 1
                    centered = is_gas(i, donor - 1) and is_gas(i, donor + 1)
                    face = reconstruct(donor, other, up if centered else None, zc, density[i],
                                       dz[donor], v, False)
                    f += v*area*face
                new[i, j-1] -= dt*f/volume[i, j-1]
                new[i, j] += dt*f/volume[i, j]
            elif low or high:
                cell = (i, j - 1) if low else (i, j)
                outward = v if low else -v
                rate = area*max(outward, 0.) + diffusion[cell]*area/(.5*dz[cell[1]])
                new[cell] -= dt*rate*density[cell]/volume[cell]
                lost += 2*np.pi*dt*rate*density[cell]
    return new, lost
