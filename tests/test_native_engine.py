"""C++ エンジン（native_core）と Python 版の突き合わせ。ライブラリ未ビルドならスキップする。

Poisson と光電離はエンジンが反復解法（許容誤差で打ち切り）、Python 版が LU なので一致は丸め誤差
ではなく許容誤差の程度になる。許容誤差を小さくして、電場と密度を相対誤差で比べる。
"""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from streamer_drift_diffusion import SimulationConfig, initialize_simulation, native, run_simulation
from streamer_drift_diffusion.electrostatics import semi_implicit_factor
from streamer_drift_diffusion.output import open_fields, open_history
from streamer_drift_diffusion.simulation import prepare_step
from streamer_drift_diffusion.simulation_types import molecular_density
from streamer_drift_diffusion.timestepping import advance_density, timestep_limits
from streamer_drift_diffusion.transport import ElectronTransport

from test_secondary_chemistry import write_table


def relative(a, b):
    return float(np.abs(a - b).max()/max(float(np.abs(a).max()), 1e-300))


@unittest.skipUnless(native.available(), "C++ core not built (cpp/build.ps1)")
class NativeEngineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.config = SimulationConfig(
            nr=16, nz=28, delta=3e-5, electrode_gap=6e-4, cathode_radius=1e-4, voltage=4000.,
            nmax=1e19, z0=4.5e-4, sr0=5e-5, sz0=5e-5, background_ionization=1e10,
            electron_diffusion=0., chemistry_table=self.folder / "rates.json", t_end=2e-11,
            output_interval=1e-11, adaptive_timestep=True, dt=1e-12, dt_max=1e-11,
            photoionization_efficiency=.05, positive_ion_mobility=2e-4, negative_ion_mobility=2.5e-4,
            poisson_tolerance=1e-12, grid_stretch_ratio=1.1, radial_uniform_cells=8,
            axial_uniform_cells=(6, 24), initial_uniform_density=1e12)
        write_table(self.config.chemistry_table, self.config,
                    fields=(0., 20., 50., 100., 200., 500., 1000., 2000., 5000., 20000.))

    def compare_steps(self, config, steps=6, field_tolerance=1e-9, density_tolerance=1e-7,
                      implicit_dt=None, component_scale=False):
        from streamer_drift_diffusion.native_engine import NativeEngine
        python, engine_state = initialize_simulation(config), initialize_simulation(config)
        density = molecular_density(config)
        options = dict(gas_density=density, avalanche_flux=config.electrode_avalanche_flux,
                       plate_neumann=config.plate_species_neumann)
        transport = ElectronTransport(python, config.delta, **options)
        engine = NativeEngine(engine_state, config, ElectronTransport(engine_state, config.delta, **options))
        self.addCleanup(engine.close)
        time = 0.
        largest_factor = 0.
        for step in range(steps):
            if implicit_dt is not None:
                largest_factor = max(largest_factor,
                                     float(semi_implicit_factor(python, config, implicit_dt).max()))
            prepare_step(python, config, time, verbose=False, implicit_dt=implicit_dt)
            expected = timestep_limits(python, config, transport=transport)
            engine.prepare(time, config.voltage, implicit_dt)
            actual = engine.limits()
            engine.sync()
            with self.subTest(step=step, stage="prepare"):
                for name in ("phi", "ex", "ey", "abs_e", "vex", "vey", "de"):
                    expected_values, actual_values = getattr(python, name), getattr(engine_state, name)
                    if component_scale and name in ("ex", "ey", "vex", "vey"):
                        # 片方の成分がほぼ0のとき（同軸の z 成分など）は、両成分の最大値で割って比べる。
                        pair = ("ex", "ey") if name in ("ex", "ey") else ("vex", "vey")
                        scale = max(float(np.abs(getattr(python, other)).max()) for other in pair)
                        difference = float(np.abs(expected_values - actual_values).max())
                        error = difference/max(scale, 1e-300)
                    else:
                        error = relative(expected_values, actual_values)
                    self.assertLess(error, field_tolerance, name)
                self.assertLess(relative(python.reaction_rates, engine_state.reaction_rates), field_tolerance)
                self.assertLess(relative(python.photoionization.rate, engine_state.photoionization.rate),
                                field_tolerance)
                for name in ("cfl", "dielectric", "chemistry", "diffusion"):
                    self.assertAlmostEqual(getattr(actual, name)/getattr(expected, name), 1., delta=field_tolerance)
                self.assertEqual(actual.limiting, expected.limiting)
            dt = expected.dt if implicit_dt is None else min(expected.dt, implicit_dt)
            dt_python, retries_python = advance_density(python, config, dt, transport=transport,
                                                        prepared=True)
            dt_engine, retries_engine = engine.advance(dt)
            engine.sync()
            with self.subTest(step=step, stage="advance"):
                self.assertEqual((dt_engine, retries_engine), (dt_python, retries_python))
                for name in python.density_names:
                    self.assertLess(relative(getattr(python, name), getattr(engine_state, name)),
                                    density_tolerance, name)
                np.testing.assert_allclose(engine_state.electron_losses, python.electron_losses, rtol=1e-9)
            time += dt_python
        return largest_factor

    def semi_implicit_config(self, **changes):
        # 誘電緩和時間が刻みより十分短くなる密度（Δt σ/ε₀ が 1 を大きく超える）。
        return replace(self.config, semi_implicit_field=True, initial_uniform_density=1e22, **changes)

    def test_semi_implicit_split_field(self):
        config = self.semi_implicit_config(analytic_laplace_field=True, laplace_flux_boundaries="outer",
                                           reaction_buffer_height=1.5e-4)
        factor = self.compare_steps(config, implicit_dt=5e-12, field_tolerance=1e-9, density_tolerance=1e-9)
        self.assertGreater(factor, 10.)

    def test_semi_implicit_dirichlet_outer_boundaries(self):
        factor = self.compare_steps(self.semi_implicit_config(), implicit_dt=5e-12)
        self.assertGreater(factor, 10.)

    def test_semi_implicit_neumann_outer_boundaries(self):
        self.compare_steps(self.semi_implicit_config(flux_neumann_boundaries=True), implicit_dt=5e-12)

    def test_semi_implicit_run_matches_python_loop(self):
        config = self.semi_implicit_config(analytic_laplace_field=True, laplace_flux_boundaries="outer")
        outputs = {}
        for native_core in (False, True):
            folder = self.folder / f"semi_{native_core}"
            run_simulation(replace(config, native_core=native_core), output_dir=folder, verbose=False)
            outputs[native_core] = folder
        python, engine = (open_fields(outputs[k]).load() for k in (False, True))
        np.testing.assert_array_equal(engine.step.values, python.step.values)
        for name in ("ne", "n2p", "o2m", "phi", "abs_e"):
            self.assertLess(relative(python[name].values, engine[name].values), 1e-7, name)
        history = open_history(outputs[False])
        np.testing.assert_allclose(open_history(outputs[True]).dt.values, history.dt.values, rtol=1e-12)
        # 誘電緩和の上限を大きく超える刻みで安定に進む。
        self.assertGreater(float((history.dt/history.dt_dielectric).max()), 5.)

    def test_split_field_with_photoionization_and_ion_drift(self):
        self.compare_steps(replace(self.config, analytic_laplace_field=True,
                                   laplace_flux_boundaries="outer", reaction_buffer_height=1.5e-4),
                           field_tolerance=1e-12, density_tolerance=1e-11)

    def test_electrode_avalanche_flux(self):
        config = replace(self.config, analytic_laplace_field=True, laplace_flux_boundaries="outer",
                         electrode_avalanche_flux=True, voltage=8000.)
        # 電極に接するセルで係数が1から大きく離れる条件であることを確かめる。
        state = initialize_simulation(config)
        transport = ElectronTransport(state, config.delta, gas_density=molecular_density(config),
                                      avalanche_flux=True)
        prepare_step(state, config, 0., verbose=False)
        transport.prepare(state)
        self.assertGreater(float(np.abs(transport.boundary_gain - 1.).max()), .1)  # 試験用の表では付着が勝ち g < 1
        self.compare_steps(config, field_tolerance=1e-11, density_tolerance=1e-11)

    def test_plate_species_neumann(self):
        config = replace(self.config, plate_species_neumann=True, electrode_avalanche_flux=True,
                         initial_uniform_density=1e16)
        # 平板で電子・負イオンが流入する（流出数が負になる）条件であることを確かめる。
        state = initialize_simulation(config)
        transport = ElectronTransport(state, config.delta, gas_density=molecular_density(config),
                                      plate_neumann=True)
        prepare_step(state, config, 0., verbose=False)
        transport.prepare(state)
        faces = transport._plate_faces
        self.assertGreater(faces.size, 0)
        self.assertTrue(np.any(transport.boundary_rates[faces] < 0.))
        # 密度が高いと微量種 O3- の相対差が 1e-10 程度になる（平板の条件を切っても同じ大きさ）。
        self.compare_steps(config, field_tolerance=1e-11, density_tolerance=3e-10)

    def test_electrode_cut_cell(self):
        config = replace(self.config, analytic_laplace_field=True, laplace_flux_boundaries="outer",
                         electrode_cut_cell=True, electrode_avalanche_flux=True)
        self.assertTrue(np.any(initialize_simulation(config).poisson.distance
                               != initialize_simulation(replace(config, electrode_cut_cell=False)).poisson.distance))
        self.compare_steps(config, field_tolerance=1e-11, density_tolerance=1e-11)
        self.compare_steps(self.semi_implicit_config(electrode_cut_cell=True), implicit_dt=5e-12)

    def test_rod_electrode(self):
        # 半球の先端を持つ円柱電極（外周・上端の電位は法線電場0）。
        config = replace(self.config, electrode_shape="rod", electrode_cut_cell=True,
                         electrode_avalanche_flux=True, plate_species_neumann=True)
        self.assertTrue(np.any(initialize_simulation(config).gas_mask
                               != initialize_simulation(self.config).gas_mask))
        # 総電位を直接解くので、電場の差は Poisson の許容誤差（1e-12）の数十倍、
        # 微量種 O3- の相対差は test_plate_species_neumann と同じ程度になる。
        self.compare_steps(config, field_tolerance=5e-11, density_tolerance=5e-10)
        self.compare_steps(self.semi_implicit_config(electrode_shape="rod", electrode_cut_cell=True),
                           implicit_dt=5e-12)

    def test_coaxial_electrode(self):
        # 同軸円筒（外周が接地、上下端は鏡映）。線の表面は格子の面と一致しないので切断セルも使う。
        # 初期の塊を線の外まで広げて（sr0）、電場・密度が z 方向にも変わるようにする。
        seed = dict(electrode_shape="coaxial", cathode_radius=1e-4, electrode_cut_cell=True, sr0=2e-4)
        config = replace(self.config, electrode_avalanche_flux=True, plate_species_neumann=True, **seed)
        self.compare_steps(config, field_tolerance=5e-11, density_tolerance=5e-10, component_scale=True)
        self.compare_steps(self.semi_implicit_config(**seed), implicit_dt=5e-12, component_scale=True)

    def test_semi_implicit_electrode_avalanche_flux_run(self):
        config = self.semi_implicit_config(analytic_laplace_field=True, laplace_flux_boundaries="outer",
                                           electrode_avalanche_flux=True)
        outputs = {}
        for native_core in (False, True):
            folder = self.folder / f"avalanche_{native_core}"
            run_simulation(replace(config, native_core=native_core), output_dir=folder, verbose=False)
            outputs[native_core] = folder
        python, engine = (open_fields(outputs[k]).load() for k in (False, True))
        np.testing.assert_array_equal(engine.step.values, python.step.values)
        for name in ("ne", "n2p", "phi", "abs_e"):
            self.assertLess(relative(python[name].values, engine[name].values), 1e-7, name)

    def test_dirichlet_outer_boundaries(self):
        self.compare_steps(self.config)

    def test_neumann_outer_boundaries(self):
        self.compare_steps(replace(self.config, flux_neumann_boundaries=True))

    def test_run_simulation_matches_python_loop(self):
        outputs = {}
        for native_core in (False, True):
            folder = self.folder / f"native_{native_core}"
            run_simulation(replace(self.config, native_core=native_core), output_dir=folder, verbose=False)
            outputs[native_core] = folder
        python, engine = (open_fields(outputs[k]).load() for k in (False, True))
        self.assertEqual(python.time.size, engine.time.size)
        np.testing.assert_array_equal(engine.step.values, python.step.values)
        for name in ("ne", "n2p", "o2m", "phi", "abs_e", "photoionization"):
            self.assertLess(relative(python[name].values, engine[name].values), 1e-7, name)
        history_python, history_engine = open_history(outputs[False]), open_history(outputs[True])
        np.testing.assert_allclose(history_engine.dt.values, history_python.dt.values, rtol=1e-12)
        for name in ("max_ne", "electron_number", "charge", "electrode_electron_loss"):
            np.testing.assert_allclose(history_engine[name].values, history_python[name].values, rtol=1e-7)

    def test_rejects_untabulated_chemistry(self):
        from streamer_drift_diffusion.native_engine import NativeEngine
        config = replace(self.config, chemistry_table=None)
        state = initialize_simulation(config)
        with self.assertRaises(ValueError):
            NativeEngine(state, config, ElectronTransport(state, config.delta,
                                                          gas_density=molecular_density(config)))

    def test_photoionization_tolerance(self):
        from streamer_drift_diffusion.native_engine import NativeEngine
        density = molecular_density(self.config)
        # 緩めた許容値でも Python 版（LU）との差はその程度に収まる。
        self.compare_steps(replace(self.config, photoionization_tolerance=1e-8), steps=2,
                           field_tolerance=1e-7, density_tolerance=1e-7)
        # 届かない許容値では、残差と反復回数を書いたエラーになる。
        config = replace(self.config, photoionization_tolerance=1e-30)
        state = initialize_simulation(config)
        engine = NativeEngine(state, config, ElectronTransport(state, config.delta, gas_density=density))
        self.addCleanup(engine.close)
        with self.assertRaisesRegex(RuntimeError, r"photoionization multigrid did not converge: .*e-.* after"):
            engine.prepare(0., config.voltage, None)
        with self.assertRaises(ValueError):
            initialize_simulation(replace(self.config, photoionization_tolerance=0.))


if __name__ == "__main__":
    unittest.main()
