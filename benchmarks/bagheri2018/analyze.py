"""Bagheri et al. (2018) ケース1の指標を出力ごとに表示する。

    python benchmarks/bagheri2018/analyze.py 出力フォルダ [出力フォルダ ...]

L = 1.25 cm - z(軸上の|E|最大)、v = 0.05 cm/ns として L - v t、
軸上の最大電場 [kV/cm]、全空間電荷 [nC]、全体の最大電場とその半径 [mm] を表示する。
論文の収束解（図から読取り）: L - vt = 0.289 (0 ns), 0.258 (1), 0.24 (2), 0.23 (3), 0.22 (4),
約0.21 (6), 約0.205 (8), 0.21 (10), 0.225 (12), 0.24 (13), 0.26 (14)。
Emaxは約160-165 kV/cmまで上がり、L≈0.8 cmで約150-153 kV/cmに下がる。Q = 0.285 nC。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from streamer_drift_diffusion.output import open_fields  # noqa: E402
from streamer_drift_diffusion.simulation_types import SimulationConfig, molecular_density  # noqa: E402

TD_TO_KV_CM = molecular_density(SimulationConfig())*1e-21/1e5

for run in sys.argv[1:]:
    fields = open_fields(run)
    z, r = fields.z.values, fields.r.values
    print(f"== {Path(run).name}  t[ns]  L[cm]  L-vt[cm]  Emax_axis[kV/cm]  Q[nC]  Emax_all[kV/cm] @r[mm]")
    for k in range(fields.sizes["time"]):
        f = fields.isel(time=k).load()
        field = f.abs_e.values*TD_TO_KV_CM
        j = int(field[0].argmax())
        t = float(fields.time.values[k])*1e9
        length = (12.5e-3 - z[j])*100
        charge = ((f.n2p + f.o2p - f.ne - f.om - f.o2m).values*f.volume.values).sum()*2*np.pi*1.602e-19*1e9
        i, jj = np.unravel_index(field.argmax(), field.shape)
        print(f"   {t:5.1f}  {length:6.3f}  {length - .05*t:7.3f}  {field[0].max():8.1f}"
              f"  {charge:7.3f}  {field.max():8.1f} @{r[i]*1e3:5.2f}")
