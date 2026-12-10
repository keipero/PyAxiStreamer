"""先端が太る仕組みを調べる: 先端付近の電場の半径分布と、衝突電離・光電離・付着の生成率を比べる。

    python benchmarks/komuro/head_budget.py 出力フォルダ 時刻ns [時刻ns ...]

時刻は出力の時刻（波形の原点から）。各時刻で、
- 先端（軸上 |E| 最大）の位置と、全体の |E| 最大の位置（軸上か、側面か）
- 先端から 0.3 mm 後ろの断面での半径分布: |E|、ne、衝突電離 S_ion、光電離 S_ph、付着 L_att
- 半径 r ごとに先端付近（先端の前後 1 mm）での |E| の最大値（先端の「縁」がどこまで強電場か）
を出す。S_ion = (k_ION_N2 N2 + k_ION_O2 O2) ne、L_att = (k_ATT2 O2 + k_ATT3 O2²) ne。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from streamer_drift_diffusion.output import open_fields  # noqa: E402

run = Path(sys.argv[1])
config = json.loads((run/"run_config.json").read_text(encoding="utf-8"))["config"]
gap = config["electrode_gap"]
root = Path(__file__).resolve().parents[2]
table = json.loads((root/config["chemistry_table"]).read_text(encoding="utf-8"))
ids = table["mechanism"]["reaction_ids"]
field, rates = np.array(table["field_td"]), np.array(table["rates_si"])


def rate(name, e):
    return np.interp(e, field, rates[:, ids.index(name)])


fields = open_fields(run)
d = gap - fields.z.values
r = fields.r.values
for t in map(float, sys.argv[2:]):
    k = int(np.argmin(np.abs(fields.time.values - t*1e-9)))
    f = fields.isel(time=k).load()
    e, ne, n2, o2, ph = (f[n].values for n in ("abs_e", "ne", "n2", "o2", "photoionization"))
    j = int(np.argmax(np.where(d > 5e-5, e[0], 0.)))
    gas = d > 5e-5
    flat = np.where(gas[None, :], e, 0.)
    im, jm = np.unravel_index(int(flat.argmax()), flat.shape)
    print(f"== t = {float(fields.time.values[k])*1e9:.2f} ns: head d = {d[j]*1e3:.3f} mm, E_axis = {e[0, j]:.0f} Td; "
          f"global max {e[im, jm]:.0f} Td at r = {r[im]*1e3:.3f} mm, d = {d[jm]*1e3:.3f} mm")
    zone = np.abs(d - d[j]) < 1e-3
    behind = int(np.argmin(np.abs(d - (d[j] - 3e-4))))
    s_ion = (rate("ION_N2", e)*n2 + rate("ION_O2", e)*o2)*ne
    l_att = (rate("ATT2_O2", e)*o2 + rate("ATT3_O2", e)*o2**2)*ne
    print("  r[mm]  Emax_head[Td]  at d[mm] | 0.3 mm behind head: E[Td]  ne[m-3]   S_ion     S_ph      L_att")
    for i in np.searchsorted(r, np.array([0., .1, .2, .3, .4, .5, .6, .8, 1., 1.2, 1.5, 2.])*1e-3):
        if i >= r.size:
            break
        jj = np.where(zone)[0][int(np.argmax(e[i, zone]))]
        print(f"  {r[i]*1e3:5.2f}  {e[i, zone].max():8.0f}   {d[jj]*1e3:7.3f} | {e[i, behind]:9.0f}  {ne[i, behind]:9.2e} "
              f"{s_ion[i, behind]:9.2e} {ph[i, behind]:9.2e} {l_att[i, behind]:9.2e}")
