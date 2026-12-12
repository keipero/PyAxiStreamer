"""電圧の違う計算（再開でつないだ出力も可）を並べ、先端位置・速度・直径・平板到達を比べる。

    python benchmarks/komuro/compare_voltages.py ラベル=出力1,出力2,...:12kV到達時刻ns [...] [--figure 図.png]

例:
    python benchmarks/komuro/compare_voltages.py \
        "25 kV=out/a,out/b:3.0311" "35 kV=out/c:2.0084" --figure figures/voltages.png

- 時刻は論文と同じく 12 kV に達した瞬間から測る。再開出力は restart_offset.txt の絶対時刻でつなぐ
  （後の出力の時刻が前の出力の最後以下のフレームは捨てる）。
- 先端・先端電場・速度・直径（ne 半値、先端の 1 mm 後ろ）・チャネル ne は analyze_k26.py と同じ定義。
- 平板到達: 軸上で ne > 1e19 m^-3 の領域が平板から 0.05 mm 以内に入った最初のフレームの時刻。
  出力の間に届いて止まった場合は failure.zarr の時刻を使う。
- 発光直径（論文の定義）: N2(C) 密度を到達時刻（未到達なら最後）まで時間積分し、視線方向に
  投影したプロファイルのガウス近似 2σ。針先から d = 1〜5 mm の断面で求める。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from streamer_drift_diffusion.output import open_fields  # noqa: E402


def frames(runs, onset):
    """つないだ出力のフレームを (時刻 ns, フレーム, 出力) で順に返す。"""
    last = -np.inf
    for run in runs:
        run = Path(run)
        offset_file = run/"restart_offset.txt"
        offset = float(offset_file.read_text()) if offset_file.exists() else 0.
        fields = open_fields(run)
        for k in range(fields.sizes["time"]):
            t = (float(fields.time.values[k]) + offset)*1e9 - onset
            if t <= last + 1e-6:
                continue
            last = t
            yield t, fields.isel(time=k), fields


def analyze(runs, onset):
    gap = json.loads((Path(runs[0])/"run_config.json").read_text(encoding="utf-8"))["config"]["electrode_gap"]
    rows, emission, arrival, previous = [], None, None, None
    for t, frame, fields in frames(runs, onset):
        d = gap - fields.z.values
        r = fields.r.values
        ne = frame.ne.values
        if t >= 0 and arrival is None:
            n2c = frame.n2c.values
            dt = t - previous if previous is not None else 0.
            emission = n2c*dt if emission is None else emission + n2c*dt
            previous = t
            dense = np.where(ne[0] > 1e19)[0]
            if dense.size and (gap - d[dense]).min() < 5e-5:
                arrival = t
        if t < 0:
            continue
        e = frame.abs_e.isel(r=0).values
        j = int(np.argmax(np.where((d > 5e-5) & (d < gap - 1e-4), e, 0.)))
        head, e_head = d[j], e[j]
        diameter = np.nan
        if head > 1.5e-3:
            jj = int(np.argmin(np.abs(d - (head - 1e-3))))
            profile = ne[:, jj]
            below = np.where(profile < .5*profile[0])[0]
            if below.size:
                i = below[0]
                diameter = 2*np.interp(.5*profile[0], [profile[i], profile[i-1]], [r[i], r[i-1]])
        mid = int(np.argmin(np.abs(d - .5*(1e-3 + head))))
        channel = ne[0, mid]*1e-6 if head > 2e-3 else np.nan
        rows.append((t, head*1e3, e_head, diameter*1e3, channel))
        if arrival is not None:
            break
    if arrival is None:
        arrival = arrival_at_failure(runs[-1], gap, onset)
    rows = np.array(rows)
    speed = np.gradient(rows[:, 1], rows[:, 0])
    return rows, speed, arrival, emission_diameters(emission, r, gap - d, gap), previous


def arrival_at_failure(run, gap, onset):
    """出力の間に平板へ届いて止まった場合、failure.zarr の時刻を到達時刻とする。"""
    import zarr
    path = Path(run)/"failure.zarr"
    if not path.exists():
        return None
    group = zarr.open(str(path), mode="r")
    ne, z = np.asarray(group["ne"])[0], np.asarray(group["z"])
    dense = np.where(ne > 1e19)[0]
    if not dense.size or z[dense].min() >= 5e-5:
        return None
    offset_file = Path(run)/"restart_offset.txt"
    offset = float(offset_file.read_text()) if offset_file.exists() else 0.
    return (float(group.attrs["time"]) + offset)*1e9 - onset


def emission_diameters(emission, r, z, gap):
    x = np.linspace(0, 4e-3, 401)

    def project(profile):
        out = np.zeros_like(x)
        for i, xi in enumerate(x):
            m = r > xi
            if m.sum() > 1:
                out[i] = 2*np.trapezoid(profile[m]*r[m]/np.sqrt(r[m]**2 - xi**2), r[m])
        return out

    result = {}
    for dmm in (1, 2, 3, 4, 5):
        j = int(np.argmin(np.abs(gap - z - dmm*1e-3)))
        p = project(emission[:, j])
        xs = np.concatenate([-x[::-1], x[1:]])
        ps = np.concatenate([p[::-1], p[1:]])
        (_, s), _ = curve_fit(lambda x, a, s: a*np.exp(-x**2/(2*s**2)), xs, ps, p0=(p[0], 5e-4))
        result[dmm] = 2*abs(s)*1e3
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--figure")
    args = parser.parse_args()
    results = {}
    for case in args.cases:
        label, rest = case.split("=", 1)
        paths, onset = rest.rsplit(":", 1)
        results[label] = analyze(paths.split(","), float(onset))
    for label, (rows, speed, arrival, emission, integrated) in results.items():
        print(f"== {label}")
        print("t[ns] head[mm] E_head[Td] speed[mm/ns] diameter[mm] ne_channel[cm^-3]")
        shown = {int(np.argmin(np.abs(rows[:, 0] - g))) for g in np.arange(0.5, rows[-1, 0] + .25, .5)}
        shown.add(len(rows) - 1)
        for k, ((t, h, e, dia, ch), v) in enumerate(zip(rows, speed)):
            if k in shown:
                print(f"{t:6.2f} {h:8.3f} {e:9.0f} {v:9.2f} {dia:9.3f} {ch:12.3e}")
        moving = rows[rows[:, 1] > 0.1]
        median = np.median(speed[rows[:, 1] > 0.1]) if len(moving) else np.nan
        print(f"inception (head > 0.1 mm): {moving[0, 0]:.2f} ns" if len(moving) else "inception: none")
        print(f"arrival: {arrival:.2f} ns" if arrival is not None else f"arrival: not reached (last {rows[-1, 0]:.2f} ns)")
        if len(moving) and arrival is not None:
            print(f"mean speed inception→arrival: {12.95/(arrival - moving[0, 0]):.2f} mm/ns")
        print(f"median speed after inception: {median:.2f} mm/ns")
        print(f"emission 2σ (integrated to {integrated:.2f} ns):",
              ", ".join(f"d={k} mm {v:.2f}" for k, v in emission.items()))
    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for label, (rows, speed, arrival, _, _) in results.items():
            line, = axes[0].plot(rows[:, 0], rows[:, 1], label=label)
            axes[1].plot(rows[:, 0], np.clip(speed, 0, None), color=line.get_color())
            axes[2].plot(rows[:, 0], rows[:, 3], color=line.get_color())
            if arrival is not None:
                axes[0].axvline(arrival, color=line.get_color(), ls=":")
        axes[0].axhline(13, color="k", lw=.8)
        axes[0].plot([6.9], [6.4], "k*", ms=10, label="paper 25 kV (6.9 ns)")
        axes[0].axvline(10.6, color="k", ls="--", lw=.8, label="paper 25 kV t_pri")
        axes[0].set(xlabel="t from 12 kV [ns]", ylabel="head from tip [mm]")
        axes[1].set(xlabel="t from 12 kV [ns]", ylabel="speed [mm/ns]", ylim=(0, None))
        axes[2].set(xlabel="t from 12 kV [ns]", ylabel="diameter (ne half, 1 mm behind head) [mm]")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        Path(args.figure).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.figure, dpi=130)


if __name__ == "__main__":
    main()
