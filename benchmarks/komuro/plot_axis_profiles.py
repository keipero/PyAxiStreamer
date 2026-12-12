"""軸上（r = 0 に最も近いセル）の |E|/N と電子密度の分布を、時刻ごとに色を変えて重ねて描く。

    python benchmarks/komuro/plot_axis_profiles.py 出力先.png 開始ns:終了ns:間隔ns ラベル=出力1,出力2,...:12kV到達時刻ns [...]

各ケースが 1 列で、上の段が |E|/N、下の段が電子密度。時刻は 12 kV に達した瞬間から数え、
再開出力は restart_offset.txt の絶対時刻でつなぐ（plot_voltage_maps.py と同じ）。
平板到達時刻（ラベルの後ろに @到達ns を付けると）より後の線は実線、前は細線にする。
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plot_voltage_maps import chain_times  # noqa: E402
from streamer_drift_diffusion.output import open_fields  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]


def axis_profile(entries, t):
    run, k, actual = min(entries, key=lambda e: abs(e[2] - t))
    f = open_fields(run)
    fr = f.isel(time=k).load()
    gas = np.asarray(fr.gas_mask.values[0], bool)
    z = np.asarray(f.z.values)[gas]
    return z, np.asarray(fr.abs_e.values[0], float)[gas], np.asarray(fr.ne.values[0], float)[gas]*1e-6, actual


def main():
    out = Path(sys.argv[1])
    start, stop, step = (float(x) for x in sys.argv[2].split(":"))
    times = np.arange(start, stop + 1e-9, step)
    cases = []
    for case in sys.argv[3:]:
        label, rest = case.split("=", 1)
        arrival = None
        if "@" in label:
            label, arrival = label.split("@")
            arrival = float(arrival)
        paths, onset = rest.rsplit(":", 1)
        cases.append((label, arrival, chain_times(paths.split(","), float(onset))))
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(times[0], times[-1])
    fig, axes = plt.subplots(2, len(cases), figsize=(6.2*len(cases), 7.5), sharex=True, squeeze=False,
                             constrained_layout=True)
    for col, (label, arrival, entries) in enumerate(cases):
        last = max(e[2] for e in entries)
        for t in times:
            if t > last + 0.05:
                break
            z, td, ne, actual = axis_profile(entries, t)
            after = arrival is not None and actual >= arrival
            kw = dict(color=cmap(norm(actual)), lw=1.6 if after else 0.8, alpha=1. if after else 0.7)
            axes[0, col].plot(z*1e3, td, **kw)
            axes[1, col].semilogy(z*1e3, np.where(ne > 0, ne, np.nan), **kw)
        title = label + (f"（平板到達 {arrival:.1f} ns、以降は太線）" if arrival is not None else "")
        axes[0, col].set_title(title, fontsize=10)
        axes[0, col].set(ylabel="軸上 |E|/N [Td]", ylim=(0, None))
        axes[1, col].set(ylabel="軸上 電子密度 [cm$^{-3}$]", xlabel="z [mm]（平板 = 0、針先 = 右端）",
                         ylim=(1e11, None))
        for ax in axes[:, col]:
            ax.grid(alpha=.3)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, location="right", shrink=.8,
                 label="12 kV に達してからの時刻 [ns]")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    main()
