"""電圧の違う計算の電子密度と電場を、軸の左右に並べた 2 次元マップで比べる。

    python benchmarks/komuro/plot_voltage_maps.py 出力先.png 時刻ns,時刻ns,... ラベル=出力1,出力2,...:12kV到達時刻ns [...]

各パネルの左半分が電子密度、右半分が |E|/N。時刻は 12 kV に達した瞬間から数える。
再開出力は restart_offset.txt の絶対時刻でつなぐ。指定時刻より後に計算が止まっている場合は
最後のフレームを描き、パネルの題に実際の時刻を書く。
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from streamer_drift_diffusion.output import open_fields  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]
R_MAX, Z_MAX = 4e-3, 13.6e-3
import os
R_MAX, Z_MAX = float(os.environ.get("MAP_RMAX", R_MAX)), float(os.environ.get("MAP_ZMAX", Z_MAX))


def chain_times(runs, onset):
    """(出力, フレーム番号, 12 kV からの時刻 ns) を時刻順に並べる。後の出力を優先する。"""
    entries = []
    for run in runs:
        offset_file = Path(run)/"restart_offset.txt"
        offset = float(offset_file.read_text()) if offset_file.exists() else 0.
        f = open_fields(run)
        times = (np.asarray(f.time.values) + offset)*1e9 - onset
        if entries:
            entries = [e for e in entries if e[2] < times[0] - 1e-6]
        entries += [(run, k, t) for k, t in enumerate(times)]
    return entries


def frame(entries, t):
    run, k, actual = min(entries, key=lambda e: abs(e[2] - t))
    f = open_fields(run)
    fr = f.isel(time=k).load()
    return (np.asarray(f.r.values), np.asarray(f.z.values), np.asarray(fr.ne.values, float)*1e-6,
            np.asarray(fr.abs_e.values, float), np.asarray(fr.gas_mask.values, bool), actual)


def main():
    out, times = Path(sys.argv[1]), [float(t) for t in sys.argv[2].split(",")]
    cases = []
    for case in sys.argv[3:]:
        label, rest = case.split("=", 1)
        paths, onset = rest.rsplit(":", 1)
        cases.append((label, chain_times(paths.split(","), float(onset))))
    ne_norm = LogNorm(float(os.environ.get("MAP_NEMIN", 1e11)), float(os.environ.get("MAP_NEMAX", 1e15)))
    e_norm = plt.Normalize(0, float(os.environ.get("MAP_EMAX", 800)))
    fig, axes = plt.subplots(len(cases), len(times), figsize=(2.9*len(times) + 1.5, 4.3*len(cases)),
                             constrained_layout=True, squeeze=False)
    for row, (label, entries) in enumerate(cases):
        for col, t in enumerate(times):
            ax = axes[row, col]
            r, z, ne, td, gas, actual = frame(entries, t)
            keep = r <= R_MAX*1.01
            ne = np.where(gas & (ne > 0), ne, np.nan)[keep]
            td = np.where(gas, td, np.nan)[keep]
            rr = r[keep]*1e3
            im_ne = ax.pcolormesh(-rr, z*1e3, ne.T, norm=ne_norm, cmap="viridis", shading="nearest",
                                  rasterized=True)
            im_e = ax.pcolormesh(rr, z*1e3, td.T, norm=e_norm, cmap="inferno", shading="nearest",
                                 rasterized=True)
            ax.axvline(0, color="w", lw=.5)
            ax.set(xlim=(-R_MAX*1e3, R_MAX*1e3), ylim=(0, Z_MAX*1e3), aspect="equal")
            ax.set_facecolor("0.6")
            stopped = actual < t - 0.05
            title = f"{label}  t = {actual:.2f} ns" + ("（停止前の最後）" if stopped else "")
            ax.set_title(title, fontsize=9)
            if col == 0:
                ax.set_ylabel("z [mm]（平板 = 0）")
            if row == len(cases) - 1:
                ax.set_xlabel("← ne   r [mm]   |E|/N →")
    fig.colorbar(im_ne, ax=axes[-1, :len(times)//2 or 1], location="bottom", shrink=.9,
                 label="電子密度 [cm$^{-3}$]（各パネルの左半分）")
    fig.colorbar(im_e, ax=axes[-1, len(times)//2:], location="bottom", shrink=.9,
                 label="|E|/N [Td]（各パネルの右半分）")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main()
