"""Bagheri et al. (2018, PSST 27 095002) テストケースの解析係数を、形式4の係数表へ書き出す。

    python benchmarks/bagheri2018/make_table.py [出力パス]

係数は電場 E [V/m] の式で、表の E/N 軸へは計算条件（1 atm, 300 K）の分子数密度で写す。
  μ = 2.3987·E^-0.26 [m²/(V s)],  D = 4.3628e-3·E^0.22 [m²/s]
  α = (1.1944e6 + 4.3666e26/E³)·exp(-2.73e7/E) [1/m],  η = 340.75 [1/m]
電離は e + N2 → 2e + N2+、付着は e + O2 → O2- で表し、どちらも速度 α·μE·ne, η·μE·ne
（n_N2 = 0.8N, n_O2 = 0.2N で割った係数）になる。

    python benchmarks/bagheri2018/make_table.py --photo [出力パス]

とするとケース3用に電離反応を光電離源（S_i = α·μE·ne、付着を引かない α）として印を付ける。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from streamer_drift_diffusion.kinetics import DRY_AIR_SPECIES_FIELDS  # noqa: E402
from streamer_drift_diffusion.simulation_types import SimulationConfig, molecular_density  # noqa: E402


def build_table(photo=False):
    config = SimulationConfig()
    density = molecular_density(config)
    td = np.concatenate(([0.], np.geomspace(1e-2, 5000., 400)))
    field = np.maximum(td, 1e-3)*density*1e-21
    mobility = 2.3987*field**-0.26
    diffusion = 4.3628e-3*field**0.22
    alpha = (1.1944e6 + 4.3666e26/field**3)*np.exp(-2.73e7/field)
    eta = 340.75
    n2, o2 = config.nitrogen_fraction*density, config.oxygen_fraction*density
    rates = np.zeros((td.size, 2))
    rates[1:, 0] = (alpha*mobility*field/n2)[1:]
    rates[1:, 1] = (eta*mobility*field/o2)[1:]
    species = list(DRY_AIR_SPECIES_FIELDS)
    index = {name: k for k, name in enumerate(species)}

    def row(**entries):
        values = [0]*len(species)
        for name, value in entries.items():
            values[index[name.replace("plus", "+").replace("minus", "-")]] = value
        return values

    mechanism = {
        "species": species,
        "reaction_ids": ["bagheri-ionization", "bagheri-attachment"],
        "orders": [row(Electron=1, N2=1), row(Electron=1, O2=1)],
        "net": [row(Electron=1, N2=-1, N2plus=1), row(Electron=-1, O2=-1, O2minus=1)],
        "photoionizing": [photo, False],
        "exp_v1": [None, None],
    }
    return {
        "schema": 4,
        "field_td": td.tolist(),
        "rates_si": rates.tolist(),
        "mechanism": mechanism,
        "mobility_n_per_m_v_s": (mobility*density).tolist(),
        "diffusion_n_per_m_s": (diffusion*density).tolist(),
        "metadata": {
            "reactions": mechanism["reaction_ids"],
            "source": "Bagheri et al. 2018 PSST 27 095002, analytic coefficients "
                      + ("(case 3, ionization is photoionizing)" if photo else "(case 1)"),
            "temperature": config.temperature,
            "nitrogen_fraction": config.nitrogen_fraction,
            "oxygen_fraction": config.oxygen_fraction,
        },
    }


if __name__ == "__main__":
    args = sys.argv[1:]
    photo = "--photo" in args
    args = [a for a in args if a != "--photo"]
    default = "bagheri_table_photo.json" if photo else "bagheri_table.json"
    out = Path(args[0]) if args else Path(__file__).with_name(default)
    out.write_text(json.dumps(build_table(photo)), encoding="utf-8")
    print(out)
