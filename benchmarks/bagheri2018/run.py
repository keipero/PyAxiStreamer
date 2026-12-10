"""Bagheri et al. (2018) テストケース1・3を実行する。

    python benchmarks/bagheri2018/run.py 設定.toml 出力フォルダ

本体は変更せず、このスクリプト内だけで次を差し替える。
  * 解析Laplace電場: 平行平板（上端 z=L が電圧V、下端 z=0 が接地）の一様電場 φ_L = z/L
  * 初期種: Gaussianは正イオンだけ。電子は背景の一様密度（initial_uniform_density）のみ
  * 光電離: 係数表に光電離反応の印がなければ計算しない（ケース1。Helmholtz求解の時間も省く）。
    印があれば（ケース3、make_table.py --photo）本体の3項Bourdon Helmholtz近似で計算する。
設定は analytic_laplace_field=true かつ 領域の高さ = electrode_gap（全域が気体）とする。
"""
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import streamer_drift_diffusion.electrostatics as electrostatics  # noqa: E402
import streamer_drift_diffusion.photoionization as photoionization  # noqa: E402
import streamer_drift_diffusion.simulation as simulation  # noqa: E402
from streamer_drift_diffusion import SimulationConfig  # noqa: E402
from streamer_drift_diffusion.grid import CylindricalGrid  # noqa: E402


def plane_potential(config, r, z):
    return z/config.electrode_gap


def plane_gradient(config, r, z):
    return np.array([0., 1./config.electrode_gap])


electrostatics.laplace_potential = plane_potential
electrostatics.laplace_field_gradient = plane_gradient
electrostatics.laplace_gradient = plane_gradient


def no_photoionization(self, impact, *, return_components=False):
    self.rate.fill(0.)
    return (self.rate, np.zeros((3, *self.rate.shape))) if return_components else self.rate



_initialize = simulation.initialize_simulation


def ion_seed_initialize(config):
    state = _initialize(config)
    state.ne[:] = config.initial_uniform_density*state.gas_mask
    return state


simulation.initialize_simulation = ion_seed_initialize


def load_config(path):
    values = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    table = values.get("chemistry_table")
    if table and not Path(table).is_absolute():
        values["chemistry_table"] = str((Path(path).parent/table).resolve())
    if values.get("axial_uniform_cells") is not None:
        values["axial_uniform_cells"] = tuple(values["axial_uniform_cells"])
    return SimulationConfig(**values)


if __name__ == "__main__":
    config = load_config(sys.argv[1])
    table = json.loads(Path(config.chemistry_table).read_text(encoding="utf-8"))
    photo = any(table["mechanism"].get("photoionizing", []))
    if not photo:
        photoionization.PhotoionizationSolver.solve = no_photoionization
    grid = CylindricalGrid(config)
    if not config.analytic_laplace_field or not np.isclose(grid.height, config.electrode_gap, rtol=1e-12):
        raise SystemExit("set analytic_laplace_field = true and make the grid height equal electrode_gap")
    print(f"grid {config.nr}x{config.nz} = {config.nr*config.nz} cells, "
          f"radius {grid.radius*1e3:.3f} mm, height {grid.height*1e3:.3f} mm, "
          f"dr {grid.dr.min()*1e6:.2f}-{grid.dr.max()*1e6:.1f} um, photoionization {'on' if photo else 'off'}",
          flush=True)
    simulation.run_simulation(config, output_dir=sys.argv[2])
