"""Komuro 50 kV ケースの軸上の先端位置と先端電場を、参照（小室コードの軸上データ）と並べて表示する。

    python benchmarks/komuro/analyze.py 参照.npz 出力フォルダ [出力フォルダ ...]

先端位置は針先（z = electrode_gap）から測った距離 d で、d > 0.05 mm の軸上 |E| の最大位置とする。
参照 npz は time [ns]、z [mm]（針先からの距離）、ey [Td]（軸上）を持つ。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from streamer_drift_diffusion.output import open_fields  # noqa: E402


def head(d, field):
    ahead = np.where(d > 0.05e-3, field, 0.)
    j = int(ahead.argmax())
    return d[j], field[j]


reference = np.load(sys.argv[1])
ref_time, ref_d, ref_e = reference["time"], reference["z"]*1e-3, reference["ey"]
for run in sys.argv[2:]:
    gap = json.loads((Path(run)/"run_config.json").read_text(encoding="utf-8"))["config"]["electrode_gap"]
    fields = open_fields(run)
    d = gap - fields.z.values
    print(f"== {Path(run).name}   t[ns]  head[mm] E[Td]   | reference t[ns] head[mm] E[Td]")
    for k in range(fields.sizes["time"]):
        t = float(fields.time.values[k])*1e9
        axis = fields.abs_e.isel(time=k, r=0).values
        h, e = head(d, axis)
        m = int(np.abs(ref_time - t).argmin())
        rh, re = head(ref_d, ref_e[m])
        print(f"   {t:6.2f}  {h*1e3:7.3f} {e:6.0f}   |   {ref_time[m]:6.3f}  {rh*1e3:7.3f} {re:6.0f}")
