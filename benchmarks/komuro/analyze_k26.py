"""Komuro et al. 2026 J. Phys. D の 25 kV・空気ケース（図 1(a)・表 1）と比べる量を出力から求める。

    python benchmarks/komuro/analyze_k26.py 出力フォルダ [12 kV 到達時刻 ns]

時刻は論文と同じく印加電圧が 12 kV に達した瞬間から測る（既定 3.0311 ns、make_waveform.py の値）。
- 先端位置: 針先（z = electrode_gap）からの距離 d で、d > 0.05 mm の軸上 |E| の最大位置。
- 先端電場: その位置の |E| [Td]（論文には記載がない参考値）。
- 速度: 先端位置の時間差分 [mm/ns]。
- 直径: 先端から 1 mm 後ろの断面で、電子密度が軸上の値の半分になる半径の 2 倍 [mm]。
- チャネル ne: 針先から 1 mm と先端の中点での軸上電子密度 [cm^-3]。
- 平板到達: 先端が d > 12.9 mm に達した最初の時刻（論文 t_pri は dI/dt 最大で定義、目安として比べる）。
論文の値: t ≈ 6.9 ns で先端 ≈ 6.4 mm、t_pri ≈ 10.6 ns、チャネル ne ≈ 1e14 cm^-3、
速度 1.11 mm/ns・直径 0.52 mm（25 kV の全ケースの中央値）。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from streamer_drift_diffusion.output import open_fields  # noqa: E402

run = Path(sys.argv[1])
onset = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0311
config = json.loads((run/"run_config.json").read_text(encoding="utf-8"))["config"]
gap = config["electrode_gap"]
fields = open_fields(run)
d = gap - fields.z.values
r = fields.r.values
rows = []
for k in range(fields.sizes["time"]):
    t = float(fields.time.values[k])*1e9 - onset
    if t < 0:
        continue
    frame = fields.isel(time=k)
    e = frame.abs_e.isel(r=0).values
    j = int(np.argmax(np.where(d > 5e-5, e, 0.)))
    head, e_head = d[j], e[j]  # abs_e は Td で保存されている
    ne = frame.ne.values
    diameter = np.nan
    behind = d < head - 1e-3
    if head > 1.5e-3 and behind.any():
        jj = int(np.argmin(np.abs(d - (head - 1e-3))))
        profile = ne[:, jj]
        below = np.where(profile < .5*profile[0])[0]
        if below.size:
            i = below[0]
            diameter = 2*np.interp(.5*profile[0], [profile[i], profile[i-1]], [r[i], r[i-1]])
    mid = int(np.argmin(np.abs(d - .5*(1e-3 + head))))
    channel = ne[0, mid]*1e-6 if head > 2e-3 else np.nan
    rows.append((t, head*1e3, e_head, diameter*1e3, channel))
rows = np.array(rows)
speed = np.gradient(rows[:, 1], rows[:, 0]) if len(rows) > 2 else np.full(len(rows), np.nan)
print("t[ns] head[mm] E_head[Td] speed[mm/ns] diameter[mm] ne_channel[cm^-3]")
for (t, h, e, dia, ch), v in zip(rows, speed):
    print(f"{t:6.2f} {h:8.3f} {e:9.0f} {v:9.2f} {dia:9.3f} {ch:12.3e}")
arrived = rows[rows[:, 1] > 12.9]
print("arrival (head > 12.9 mm):", f"{arrived[0, 0]:.2f} ns" if len(arrived) else "not yet",
      "| paper t_pri ≈ 10.6 ns")
print("head at 6.9 ns:", f"{np.interp(6.9, rows[:, 0], rows[:, 1]):.2f} mm" if rows[-1, 0] >= 6.9 else "not yet",
      "| paper ≈ 6.4 mm")
