"""同軸円筒電極（electrode_shape="coaxial"）の検証。

対称軸が中心の線の軸で、半径 a 以下が線、外周 r = b が接地、上下端は鏡映の境界。
- 線のセルは全ての高さで r <= a。外周の面が接地面（boundary_kind 1）、上下端が鏡映面。
- 空間電荷がなければ電位は V ln(b/r)/ln(b/a)（線の表面と格子の面が一致する場合）。
- 上下端では電位・粒子・光電離とも流れが0で、線にそって一様な初期値は一様なまま進む。
- 解析Laplace電場・flux_neumann_boundaries とは併用できない。
"""
from pathlib import Path
import math
import tempfile
import unittest

import numpy as np

from streamer_drift_diffusion import SimulationConfig, initialize_simulation
from streamer_drift_diffusion.simulation import prepare_step
from streamer_drift_diffusion.simulation_types import molecular_density
from streamer_drift_diffusion.timestepping import advance_density, timestep_limits
from streamer_drift_diffusion.transport import ElectronTransport

from test_secondary_chemistry import write_table

VOLTAGE = 1000.


def coaxial_config(**changes):
    # 線の半径 a = 5 セル、外周 b = 40 セル（a は格子の面に一致する）。
    options = dict(nr=40, nz=6, delta=5e-5, cathode_radius=2.5e-4, electrode_shape="coaxial",
                   voltage=VOLTAGE, nmax=0., background_ionization=0., t_end=0.)
    options.update(changes)
    return SimulationConfig(**options)


class CoaxialElectrodeTests(unittest.TestCase):
    def test_geometry(self):
        state = initialize_simulation(coaxial_config())
        grid = state.grid
        metal = grid.rh < 2.5e-4
        self.assertTrue(np.array_equal(state.gas_mask, np.broadcast_to(~metal[:, None], grid.shape)))
        radial, axial = grid.face_ids
        self.assertTrue((grid.boundary_kind[radial[-1]] == 1).all())
        self.assertTrue((grid.boundary_kind[axial[:, 0]] == 2).all())
        self.assertTrue(grid.mirror_faces[axial[:, 0]].all() and grid.mirror_faces[axial[:, -1]].all())
        self.assertEqual(int(grid.mirror_faces.sum()), 2*grid.shape[0])

    def test_laplace_potential(self):
        errors = []
        for refine in (1, 2):
            config = coaxial_config(nr=40*refine, delta=5e-5/refine)
            state = initialize_simulation(config)
            grid = state.grid
            phi = state.poisson.solve(np.zeros(grid.shape), VOLTAGE)
            a, b = config.cathode_radius, grid.radius
            gas = grid.rh > a
            exact = VOLTAGE*np.log(b/grid.rh[gas])/math.log(b/a)
            errors.append(float(np.abs(phi[gas] - exact[:, None]).max()))
            # 全ての高さで同じ値。
            self.assertLess(float(np.ptp(phi[gas], axis=1).max()), 1e-9*VOLTAGE)
        # 2次精度: 格子幅を半分にすると誤差は約1/4（粗い方でも印加電圧の0.3%未満）。
        self.assertLess(errors[0], 3e-3*VOLTAGE)
        self.assertLess(errors[1], errors[0]/3.)

    def test_mirror_ends_keep_uniform_discharge(self):
        # 線にそって一様な電子・イオンと電場は、上下端が鏡映なら一様なまま進み、上下端から何も出ない。
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        config = coaxial_config(nmax=0., initial_uniform_density=1e16, background_ionization=1e10,
                                photoionization_efficiency=.05, positive_ion_mobility=2e-4,
                                negative_ion_mobility=2.5e-4, adaptive_timestep=True, dt=1e-12,
                                dt_max=1e-11, voltage=8000., chemistry_table=Path(temporary.name)/"rates.json")
        write_table(config.chemistry_table, config,
                    fields=(0., 20., 50., 100., 200., 500., 1000., 2000., 5000., 20000.))
        state = initialize_simulation(config)
        transport = ElectronTransport(state, config.delta, gas_density=molecular_density(config),
                                      plate_neumann=True)
        time = 0.
        for _ in range(5):
            prepare_step(state, config, time, verbose=False)
            dt = timestep_limits(state, config, transport=transport).dt
            dt, _ = advance_density(state, config, dt, transport=transport, prepared=True)
            time += dt
        for name in ("ne", "n2p", "o2m"):
            values = getattr(state, name)[state.gas_mask[:, 0]]
            self.assertLess(float(np.ptp(values, axis=1).max()), 1e-9*float(values.max()), name)
        self.assertEqual(float(state.electron_losses[2]), 0.)
        self.assertGreater(float(np.abs(state.electron_losses[:2]).sum()), 0.)

    def test_validation(self):
        for option in (dict(analytic_laplace_field=True), dict(flux_neumann_boundaries=True),
                       dict(laplace_flux_boundaries="outer")):
            with self.assertRaises(ValueError):
                initialize_simulation(coaxial_config(**option))


if __name__ == "__main__":
    unittest.main()
