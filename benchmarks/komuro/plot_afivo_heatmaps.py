"""afivo と PyAxiStreamer の電子密度・電場を、軸の左右に並べた 2 次元ヒートマップで比べる。

    python benchmarks/komuro/plot_afivo_heatmaps.py afivo_npz_dir 出力先フォルダ

afivo_npz_dir には afivo の plot_raw_data.py -save_npz で作った e_<i>.npz と
electric_fld_<i>.npz（i は出力番号、時刻 = i × 0.25 ns）を置く。
時刻は 12 kV 到達（絶対時刻 3.0311 ns）から数える。
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from streamer_drift_diffusion.output import open_fields  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
npz_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

ONSET = 3.0311e-9
N_GAS = 1.01325e5/(1.380649e-23*300.)
TIP_R, TIP_Z = 500e-6, 13e-3
R_MAX, Z_MAX = 4e-3, 13.5e-3
AFIVO_FRAMES = (28, 36, 44, 52)          # 絶対時刻 7, 9, 11, 13 ns
OUT = root/"benchmarks/komuro/out"
# (表示名, [(出力フォルダ, 再開時刻 [s]), ...]) 。再開の連なりを時刻の早い順に並べる。
OURS = (
    ("PyAxiStreamer（元の係数、Biagi）",
     [("k26_V25_air_10um_tall_rx_av_cut", 3.0e-9), ("k26_V25_air_10um_av_cut_to20", 10.1e-9)]),
    ("PyAxiStreamer（電離・付着を afivo にそろえた）",
     [("k26_V25_air_10um_cut_phelps_all", 3.0e-9), ("k26_V25_air_10um_cut_phelps_all_b", 5.1e-9)]),
)


def ours_frame(chain, t_abs):
    """再開の連なりから絶対時刻 t_abs の (r, z, ne, |E| [Td], 気体マスク) を返す。"""
    for folder, offset in reversed(chain):
        f = open_fields(OUT/folder)
        times = np.asarray(f.time.values) + offset
        k = int(np.argmin(np.abs(times - t_abs)))
        if abs(times[k] - t_abs) < 2e-11:
            fr = f.isel(time=k).load()
            return (np.asarray(f.r.values), np.asarray(f.z.values), np.asarray(fr.ne.values, float),
                    np.asarray(fr.abs_e.values, float), np.asarray(fr.gas_mask.values, bool))
    raise ValueError(f"no frame at {t_abs*1e9:.2f} ns in {chain}")


def afivo_frame(i):
    """afivo の出力番号 i の (r, z, ne, |E| [Td])。電極内は NaN。"""
    e, fld = np.load(npz_dir/f"e_{i}.npz"), np.load(npz_dir/f"electric_fld_{i}.npz")
    r, z = e["arr_0"], e["arr_1"]
    inside = z[None, :] >= TIP_Z + r[:, None]**2/(2*TIP_R)  # 双曲面の先端を放物面で近似
    ne = np.where(inside, np.nan, e["uniform_data"])
    td = np.where(inside, np.nan, fld["uniform_data"]/N_GAS*1e21)
    return r, z, ne, td, float(e["time"])


def draw(quantity):
    fig, axes = plt.subplots(len(OURS), len(AFIVO_FRAMES), figsize=(15, 12.5), constrained_layout=True)
    if quantity == "ne":
        norm, cmap, label = LogNorm(1e11, 1e15), "viridis", "電子密度 [cm$^{-3}$]"
    else:
        norm, cmap, label = plt.Normalize(0, 800), "inferno", "|E| [Td]"
    for row, (name, chain) in enumerate(OURS):
        for col, i in enumerate(AFIVO_FRAMES):
            ax = axes[row, col]
            ra, za, nea, tda, t_abs = afivo_frame(i)
            ro, zo, neo, tdo, gas = ours_frame(chain, t_abs)
            va = nea*1e-6 if quantity == "ne" else tda
            vo = np.where(gas, neo*1e-6 if quantity == "ne" else tdo, np.nan)
            if quantity == "ne":
                va, vo = np.where(va > 0, va, np.nan), np.where(vo > 0, vo, np.nan)
            keep = ro <= R_MAX*1.01
            im = ax.pcolormesh(-ra*1e3, za*1e3, va.T, norm=norm, cmap=cmap, shading="nearest", rasterized=True)
            ax.pcolormesh(ro[keep]*1e3, zo*1e3, vo[keep].T, norm=norm, cmap=cmap, shading="nearest",
                          rasterized=True)
            ax.axvline(0, color="w", lw=.6, ls="--")
            ax.set_xlim(-R_MAX*1e3, R_MAX*1e3)
            ax.set_ylim(0, Z_MAX*1e3)
            ax.set_aspect("equal")
            ax.set_facecolor("0.75")
            ax.set_title(f"12 kV から {(t_abs - ONSET)*1e9:.2f} ns", fontsize=11)
            ax.text(.03, .985, "afivo", transform=ax.transAxes, color="w", va="top", fontsize=9)
            ax.text(.97, .985, "PyAxi", transform=ax.transAxes, color="w", va="top", ha="right", fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{name}\n\nz [mm]（平板 = 0、針先端 = 13）", fontsize=10)
            if row == len(OURS) - 1:
                ax.set_xlabel("← afivo   r [mm]   PyAxiStreamer →")
    fig.colorbar(im, ax=axes, shrink=.6, label=label)
    fig.suptitle(f"25 kV・空気：左半分 = afivo、右半分 = PyAxiStreamer（{label}）", fontsize=13)
    path = out_dir/f"heatmap_{quantity}_afivo_vs_pyaxi.png"
    fig.savefig(path, dpi=130)
    print(path)


for q in ("ne", "E"):
    draw(q)
