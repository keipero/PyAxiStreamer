"""共有の円筒有限体積格子に対する陽的な電子輸送。"""

import numpy as np
from numba import njit


MAX_FACE_RATIO = 2.


@njit(cache=True)
def prepare_coefficients(speed, coefficient, gas, radial, axial, low, high,
                         low_gas, high_gas, interior, area, volume, distance, gain):
    """面係数を作り、セルごとの最大流出頻度を集計する。

    gainは吸収面の外向き移流に掛ける係数（面ごと、通常1）。セル内のなだれ増倍を含める
    ときに1より大きくなり、吸収係数と刻みの上限の両方に入る。
    """
    advection = np.empty_like(speed)
    diffusion = np.empty_like(speed)
    absorption = np.zeros_like(speed)
    for face in range(speed.size):
        left_gas, right_gas = low_gas[face], high_gas[face]
        left = coefficient[low[face]] if left_gas else 0.
        right = coefficient[high[face]] if right_gas else 0.
        value = left + right
        if interior[face] and value > 0.:
            value = 2.*left*right/value
        diffusion[face] = value*area[face]/distance[face]
        advection[face] = speed[face]*area[face]
        if left_gas != right_gas:
            outward = speed[face] if left_gas else -speed[face]
            absorption[face] = area[face]*max(outward, 0.)*gain[face] + diffusion[face]
        if not (np.isfinite(advection[face]) and np.isfinite(diffusion[face])
                and np.isfinite(absorption[face])):
            raise FloatingPointError("nonfinite transport face coefficients")

    transport_max, diffusion_max = 0., 0.
    nr = radial.shape[0] - 1
    for j in range(axial.shape[1] - 1):
        for i in range(nr):
            cell = i + nr*j
            if not gas[cell]:
                continue
            faces = (radial[i, j], radial[i+1, j], axial[i, j], axial[i, j+1])
            diff, drift = 0., 0.
            for side, face in enumerate(faces):
                diff += diffusion[face]
                outward = advection[face] if side % 2 else -advection[face]
                drift += max(outward, 0.)*(MAX_FACE_RATIO if interior[face] else gain[face])
            diffusion_max = max(diffusion_max, diff/volume[cell])
            transport_max = max(transport_max, (diff + drift)/volume[cell])
    if not np.isfinite(transport_max):
        raise FloatingPointError("nonfinite transport frequency")
    return advection, diffusion, absorption, transport_max, diffusion_max


@njit(cache=True)
def face_fluxes(old, centered, radial, axial, low, high, low_gas,
                interior, area, volume, advection, diffusion, absorption,
                boundary_sources, width_r, width_z, rh, dt):
    """正の座標方向を正とする、面積を掛けた電子流束を返す。

    移流はMC制限のMUSCLで、勾配・外挿は座標上の距離で評価する（不等間隔・円筒でも
    幾何的に一貫）。面値は風上セル中心から面までの距離と半時間の移動距離で外挿する。
    """
    nr = radial.shape[0] - 1
    n_axial = axial.size
    flux = np.zeros(area.size)
    for face in range(area.size):
        if interior[face]:
            left, right = low[face], high[face]
            difference = old[right] - old[left]
            flow = advection[face]
            flux[face] = -diffusion[face]*difference
            if flow != 0.:
                # 面番号は軸方向面が先、半径面が後。Fortran順の隣接差は半径で1、軸方向でnr。
                axis = 0 if face >= n_axial else 1
                step = 1 if axis == 0 else nr
                if flow > 0.:
                    donor, other, upwind, direction = left, right, left - step, 1.
                else:
                    donor, other, upwind, direction = right, left, right + step, -1.
                if axis == 0:
                    w_donor, w_other = width_r[donor % nr], width_r[other % nr]
                else:
                    w_donor, w_other = width_z[donor // nr], width_z[other // nr]
                # 勾配は流れ方向の微分。風上→donor→otherは常に流れの向きに並ぶ。
                h_down = .5*(w_donor + w_other)
                downwind = direction*difference/h_down
                slope = downwind
                if centered[axis, donor]:
                    w_up = width_r[upwind % nr] if axis == 0 else width_z[upwind // nr]
                    h_up = .5*(w_donor + w_up)
                    up = (old[donor] - old[upwind])/h_up
                    central = (old[other] - old[upwind])/(h_up + h_down)
                    slope = 0.
                    if (up > 0. and downwind > 0.) or (up < 0. and downwind < 0.):
                        magnitude = min(2.*abs(up), 2.*abs(downwind), abs(central))
                        slope = magnitude if up > 0. else -magnitude
                elif axis == 0 and donor % nr == 0:
                    # 軸対称な二次分布 a+b·r² では、最初の中心の勾配は隣接差分の2r0/(r0+r1)倍。
                    slope *= 2.*rh[0]/(rh[0] + rh[1])
                center = old[donor]
                density = center + slope*.5*(w_donor - dt*abs(flow)/area[face])
                density = min(max(density, 0.), MAX_FACE_RATIO*center)
                flux[face] += flow*density
        elif absorption[face] != 0.:
            donor = low[face] if low_gas[face] else high[face]
            rate = absorption[face]*old[donor]
            flux[face] = rate if low_gas[face] else -rate

    for face in range(boundary_sources.size):
        source = boundary_sources[face]
        if source >= 0:
            # コピーするのは単位面積当たりの流束。円筒面積は境界面で評価する。
            flux[face] = flux[source]*area[face]/area[source]
    return flux


@njit(cache=True)
def transport_update(old, gas, centered, radial, axial, low, high, low_gas,
                     interior, area, volume, advection, diffusion, absorption,
                     boundary_kind, boundary_sources, width_r, width_z, rh, dt):
    """旧密度から新密度と、境界を通過した符号付き電子数を返す。"""
    flux = face_fluxes(old, centered, radial, axial, low, high, low_gas,
                       interior, area, volume, advection, diffusion, absorption,
                       boundary_sources, width_r, width_z, rh, dt)
    losses = np.zeros(3)
    for face in range(area.size):
        if not interior[face]:
            losses[boundary_kind[face]] += flux[face] if low_gas[face] else -flux[face]
    nr, nz = radial.shape[0] - 1, axial.shape[1] - 1
    new = old.copy()
    for j in range(nz):
        for i in range(nr):
            cell = i + nr*j
            if gas[cell]:
                net = (flux[radial[i, j]] - flux[radial[i+1, j]]
                       + flux[axial[i, j]] - flux[axial[i, j+1]])
                new[cell] += dt*net/volume[cell]
    return new, (2.*np.pi*dt)*losses
