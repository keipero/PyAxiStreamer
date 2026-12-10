"""解析Laplace電場と空間電荷電場の分割（Komuro方式）と針電極の扱いを検証する。

    python benchmarks/komuro/check_split.py

1. 解析解との比較: 25 kV ケース（k26_V25_air_25um.toml）の格子に、針から離れたギャップ中央に
   ガウス分布の正電荷を置き、空間電荷電位 φ_p を本体の Poisson ソルバで解く。
   境界は本体と同じ（平板 z=0 と上端 z=H で φ_p=0、外周 r=R で ∂φ_p/∂r=0）。
   この領域の厳密解を固有関数展開 sin(mπz/H) J0(λ_k r)（J0'(λ_k R)=0）で求め、軸上の電場を比べる。
   針（電極セル）は電荷から遠いので無視できる程度の差しか生まない。
2. 針の近くの格子収束: 針先から 1 mm 下に同じ電荷を置き、25 µm と 10 µm の格子で φ_p と軸上電場を比べる。
   階段状の針（φ_p=0）が先端付近の空間電荷電場をどれだけ変えるかを見る。
3. 全電場の内訳: 同じ配置で、軸上の解析 Laplace 電場 V·E_L と空間電荷電場 E_p の大きさを並べる。
"""
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import j0, j1, jn_zeros

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from streamer_drift_diffusion import SimulationConfig, initialize_simulation  # noqa: E402

EPS0 = 8.8541878128e-12
Q_DENSITY = 10.   # ガウス分布の最大電荷密度 [C/m^3]（正イオン 6e19 m^-3 程度）
SIGMA = 1e-4      # ガウス分布の幅 [m]


def load(name, **changes):
    values = tomllib.loads((root/"benchmarks"/"komuro"/name).read_text(encoding="utf-8"))
    values["axial_uniform_cells"] = tuple(values["axial_uniform_cells"])
    values["chemistry_table"] = str(root/values["chemistry_table"])
    values["voltage_waveform_file"] = str(root/values["voltage_waveform_file"])
    values.update(native_core=False, semi_implicit_field=False, **changes)
    return SimulationConfig(**values)


def gaussian(state, z0):
    grid = state.grid
    r, z = np.meshgrid(grid.rh, grid.zh, indexing="ij")
    return Q_DENSITY*np.exp(-(r**2 + (z - z0)**2)/(2*SIGMA**2))*state.gas_mask


def axis_field(state, phi):
    """軸上（最初のセル列）の E_z = -dφ/dz をセル中心の中点で返す。"""
    z = state.grid.zh
    return .5*(z[1:] + z[:-1]), -np.diff(phi[0])/np.diff(z)


def exact_potential(state, rho, z_points, modes_z=600, modes_r=300):
    """平板 z=0,H で 0、外周 R で Neumann の領域の厳密解（軸上 r=0）を固有関数展開で求める。"""
    grid = state.grid
    H, R = grid.height, grid.radius
    vol = grid.volume   # r dr dz（本体の体積は 2π を含まない）
    r = grid.rh[:, None]
    z = grid.zh[None, :]
    lam = np.concatenate(([0.], jn_zeros(1, modes_r - 1)/R))
    kz = np.arange(1, modes_z + 1)*np.pi/H
    weights = rho*vol
    profiles = np.array([(weights*j0(l*r)).sum(axis=0) for l in lam])       # (K, nz)
    norm_r = np.where(lam == 0, R**2/2, R**2/2*j0(lam*R)**2)
    coef = profiles @ np.sin(np.outer(z[0], kz))/(norm_r[:, None]*H/2)       # (K, M)
    coef /= EPS0*(lam[:, None]**2 + kz[None, :]**2)
    return np.sin(np.outer(z_points, kz)) @ coef.sum(axis=0)                 # 軸上 J0(0) = 1


def main():
    base = load("k26_V25_air_25um.toml")
    state = initialize_simulation(base)
    grid = state.grid
    print(f"grid {base.nr}x{base.nz}, R = {grid.radius*1e3:.3f} mm, H = {grid.height*1e3:.3f} mm, "
          f"needle tip z = {base.electrode_gap*1e3:.1f} mm")

    # 1. ギャップ中央の電荷と厳密解
    z0 = 6.5e-3
    rho = gaussian(state, z0)
    phi_p = state.poisson.solve(rho/EPS0, 0.).copy()  # ソルバの電荷源は ρ/ε₀ [V/m²]
    zc = grid.zh
    pick = np.where((np.abs(zc - z0) > 3*SIGMA) & (np.abs(zc - z0) < 3e-3))[0]
    exact = exact_potential(state, rho, zc[pick])
    numeric = phi_p[0, pick]
    rel = np.abs(numeric - exact).max()/np.abs(exact).max()
    print(f"\n1. charge at z = {z0*1e3:.1f} mm (gap centre): axis φ_p numeric vs exact eigenfunction series")
    for i in pick[::12]:
        e = exact[list(pick).index(i)]
        print(f"   z = {zc[i]*1e3:6.3f} mm  φ_p = {phi_p[0, i]:9.2f} V  exact {e:9.2f} V  ({(phi_p[0, i] - e)/e*100:+.2f}%)")
    print(f"   max relative difference on axis (|z - z0| = 0.3-3 mm): {rel*100:.2f}%")
    print(f"   φ_p at the charge centre: {phi_p[0, np.argmin(np.abs(zc - z0))]:.1f} V")

    # 2. 針先近くの電荷: 25 µm と 10 µm
    z1 = base.electrode_gap - 1e-3
    print(f"\n2. charge 1 mm below the needle tip (z = {z1*1e3:.1f} mm): 25 µm vs 10 µm grid")
    results = {}
    for name in ("k26_V25_air_25um.toml", "k26_V25_air_10um.toml"):
        config = load(name)
        s = state if name.endswith("25um.toml") else initialize_simulation(config)
        p = s.poisson.solve(gaussian(s, z1)/EPS0, 0.).copy()
        zf, ez = axis_field(s, p)
        laplace = config.impulse_peak_voltage*s.poisson.laplace_cells
        _, el = axis_field(s, laplace)
        results[name] = (zf, ez, el, s.grid.zh, p[0])
    za, ea, la, zca, pa = results["k26_V25_air_25um.toml"]
    zb, eb, lb, zcb, pb = results["k26_V25_air_10um.toml"]
    print("   d from tip [mm]   E_p 25um [kV/cm]  E_p 10um [kV/cm]  diff    V·E_L 25um [kV/cm] (V = 25 kV)")
    for dist in (0.1, 0.3, 0.5, 0.8, 1.2, 1.5, 2.0, 3.0):
        zq = base.electrode_gap - dist*1e-3
        a, b = np.interp(zq, za, ea), np.interp(zq, zb, eb)
        print(f"   {dist:6.2f}            {a/1e5:10.2f}        {b/1e5:10.2f}     {(a - b)/b*100:+6.2f}%   {np.interp(zq, za, la)/1e5:10.2f}")
    print(f"   φ_p at the charge centre: 25 µm {np.interp(z1, zca, pa):.1f} V, 10 µm {np.interp(z1, zcb, pb):.1f} V")


if __name__ == "__main__":
    main()
