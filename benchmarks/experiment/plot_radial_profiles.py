"""同軸円筒（electrode_shape="coaxial"）の計算の、半径方向の |E|/N と電子密度を時刻ごとに重ねて描く。

    python benchmarks/experiment/plot_radial_profiles.py 出力先.png 出力フォルダ 開始ns:終了ns:間隔ns

軸方向の真ん中の行を使う（線にそって一様な計算ならどの行も同じ）。横軸は線の中心からの距離。
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from streamer_drift_diffusion.output import open_fields  # noqa: E402

plt.rcParams["font.family"] = ["Yu Gothic", "MS Gothic", "sans-serif"]


def main():
    out, folder = Path(sys.argv[1]), sys.argv[2]
    start, stop, step = (float(x) for x in sys.argv[3].split(":"))
    fields = open_fields(folder)
    times = fields.time.values*1e9
    wanted = np.arange(start, stop + step/2, step)
    frames = sorted({int(np.argmin(abs(times - t))) for t in wanted})
    gas = np.asarray(fields.gas_mask.values)
    gas = gas[0] if gas.ndim == 3 else gas
    row = gas.shape[1]//2
    radius = np.asarray(fields.r.values)
    faces = np.append(radius, 2*radius[-1] - radius[-2])
    centre = .5*(faces[:-1] + faces[1:])*1e3
    keep = gas[:, row]
    figure, axes = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
    colours = plt.cm.viridis(np.linspace(0, 1, len(frames)))
    for colour, k in zip(colours, frames):
        frame = fields.isel(time=k)
        axes[0].plot(centre[keep], np.asarray(frame.abs_e.values)[keep, row], color=colour, lw=1)
        axes[1].semilogy(centre[keep], np.asarray(frame.ne.values)[keep, row]*1e-6, color=colour, lw=1)
    axes[0].set(ylabel="|E|/N [Td]", ylim=(0, None))
    axes[1].set(ylabel="電子密度 [cm⁻³]", xlabel="線の中心からの距離 r [mm]（線の表面 = 1 mm、GND = 30 mm）",
                ylim=(1e5, None))
    for axis in axes:
        axis.grid(alpha=.3)
    mappable = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(times[frames[0]], times[frames[-1]]))
    figure.colorbar(mappable, ax=axes, label="時刻 [ns]（波形の始まりから）")
    figure.savefig(out, dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
