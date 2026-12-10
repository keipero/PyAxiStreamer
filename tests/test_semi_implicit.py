"""半陰的Poisson（semi_implicit_field）の Python 版の検査。C++ エンジンとの突き合わせは test_native_engine。"""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from streamer_drift_diffusion import SimulationConfig, initialize_simulation, run_simulation
from streamer_drift_diffusion.electrostatics import calculate_charge_density, semi_implicit_factor
from streamer_drift_diffusion.output import open_history
from streamer_drift_diffusion.simulation import prepare_step

from test_secondary_chemistry import write_table


class SemiImplicitPoissonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.config = SimulationConfig(
            nr=12, nz=20, delta=3e-5, electrode_gap=4.5e-4, cathode_radius=1e-4, voltage=4000.,
            nmax=1e19, z0=3e-4, sr0=5e-5, sz0=5e-5, background_ionization=0., electron_diffusion=0.,
            chemistry_table=self.folder / "rates.json", t_end=2e-11, output_interval=1e-11,
            adaptive_timestep=True, dt=1e-12, dt_max=1e-11, photoionization_efficiency=.05,
            positive_ion_mobility=2e-4, negative_ion_mobility=2.5e-4, initial_uniform_density=1e22,
            semi_implicit_field=True)
        write_table(self.config.chemistry_table, self.config,
                    fields=(0., 20., 50., 100., 200., 500., 1000., 2000., 5000., 20000.))

    def solve_both(self, config, factor_scale):
        state = initialize_simulation(config)
        calculate_charge_density(state, config)
        state.rho[:] += 1e3*np.sin(np.arange(state.rho.size).reshape(state.rho.shape))*state.gas_mask
        explicit = state.poisson.solve(state.rho, config.voltage).copy()
        factor = factor_scale*np.ones(state.grid.n_faces)
        implicit = state.poisson.solve(state.rho, config.voltage, factor).copy()
        return state, explicit, implicit

    def test_zero_factor_is_ordinary_poisson(self):
        for changes in ({}, {"analytic_laplace_field": True, "laplace_flux_boundaries": "outer"},
                        {"flux_neumann_boundaries": True}):
            with self.subTest(**changes):
                _, explicit, implicit = self.solve_both(replace(self.config, **changes), 0.)
                np.testing.assert_allclose(implicit, explicit, rtol=1e-10, atol=1e-9)

    def test_uniform_factor_scales_space_charge_potential(self):
        # 一様な係数 c なら (1+c) L φ_p = ρV - V c S（S は解析Laplace電場の面流束の外向き和）。
        # S は φ_L の離散的な発散（打ち切り誤差の程度）で、通常の分割では捨てている。
        # よって φ_p = (φ_p,通常 - V c L⁻¹S)/(1+c)。
        config = replace(self.config, analytic_laplace_field=True, laplace_flux_boundaries="outer")
        state, explicit, implicit = self.solve_both(config, 3.)
        grid, poisson, gas = state.grid, state.poisson, state.gas_mask
        laplace = config.voltage*poisson.laplace_cells
        flux = poisson.laplace_face_field*grid.area
        outward = np.where(gas, grid.sum_faces(flux, -flux), 0.)
        response = poisson.solve(outward/grid.volume, 0.).copy()
        expected = (explicit - laplace - config.voltage*3.*response)/4.
        np.testing.assert_allclose((implicit - laplace)[gas], expected[gas], rtol=1e-9, atol=1e-9)
        # 離散的な発散の寄与は印加電圧に比べて小さい。
        self.assertLess(float(np.abs(response[gas]).max()), 5e-3)

    def test_factor_uses_previous_mobility_and_all_charges(self):
        state = initialize_simulation(self.config)
        prepare_step(state, self.config, 0., verbose=False)
        factor = semi_implicit_factor(state, self.config, 5e-12)
        e_over_eps = self.config.elementary_charge/self.config.vacuum_permittivity
        mobility = state.grid.pack_faces(state.mobility_r, state.mobility_z)
        low, high = state.grid.adjacent(np.where(state.gas_mask, state.ne, 0.))
        electron = 5e-12*e_over_eps*mobility*np.maximum(low, high)*(state.grid.area > 0.)
        self.assertTrue(np.all(factor >= electron*(1. - 1e-12)))
        self.assertGreater(float(factor.max()), 10.)

    def test_runs_stably_beyond_dielectric_limit(self):
        config = replace(self.config, analytic_laplace_field=True, laplace_flux_boundaries="outer")
        run_simulation(config, output_dir=self.folder/"semi", verbose=False)
        history = open_history(self.folder/"semi")
        self.assertGreater(float((history.dt/history.dt_dielectric).max()), 5.)
        self.assertNotIn("dielectric", set(history.limiting.values.tolist()))


if __name__ == "__main__":
    unittest.main()
