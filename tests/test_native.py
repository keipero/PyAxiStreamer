"""C++ 計算核と Python（Numba）版の突き合わせ。ライブラリ未ビルドならスキップする。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse.linalg import spsolve

from streamer_drift_diffusion import SimulationConfig, initialize_simulation, native
from streamer_drift_diffusion import _transport_kernel as kernel
from streamer_drift_diffusion.electrostatics import PoissonSolver
from streamer_drift_diffusion.transport import ElectronTransport


def stretched(**overrides):
    base = dict(nr=10, nz=14, delta=1e-4, electrode_gap=100., voltage=0., nmax=0.,
                background_ionization=0., grid_stretch_ratio=1.15,
                radial_uniform_cells=4, axial_uniform_cells=(3, 9))
    base.update(overrides)
    return SimulationConfig(**base)


def random_state(rng, config):
    state = initialize_simulation(config)
    state.gas_mask[2, 5:7] = False
    state.gas_mask[7:, 11:] = False
    state.ne[:] = np.exp(rng.uniform(-3., 3., state.ne.shape))*state.gas_mask
    state.vex[:] = rng.uniform(-2e3, 2e3, state.vex.shape)
    state.vey[:] = rng.uniform(-2e3, 2e3, state.vey.shape)
    state.vex[0] = 0.
    state.de[:] = rng.uniform(0., .05, state.ne.shape)
    state.de[::4] = 0.
    return state


@unittest.skipUnless(native.available(), "C++ core not built (cpp/build.ps1)")
class TransportKernelTests(unittest.TestCase):
    CONFIGS = (stretched(), stretched(grid_stretch_ratio=1., radial_uniform_cells=None,
                                      axial_uniform_cells=None))

    def inputs(self, rng, config):
        state = random_state(rng, config)
        transport = ElectronTransport(state, config.delta)
        grid = state.grid
        speed = grid.pack_faces(state.vex, state.vey)
        coefficient = np.where(transport.gas, state.de, 0.).ravel(order="F")
        gain = np.ones(grid.area.size)
        gain[transport.boundary] = rng.uniform(.5, 4., int(transport.boundary.sum()))
        prepare = (speed, coefficient, transport._gas_flat, *grid.face_ids, grid.low, grid.high,
                   transport.low_gas, transport.high_gas, transport.interior,
                   transport._coefficient_area, transport._volume, transport.distance, gain)
        return state, transport, prepare

    def test_prepare_coefficients_is_bitwise_identical(self):
        rng = np.random.default_rng(11)
        for config in self.CONFIGS:
            for trial in range(3):
                with self.subTest(uniform=config.grid_stretch_ratio == 1., trial=trial):
                    _, _, prepare = self.inputs(rng, config)
                    expected = kernel.prepare_coefficients(*prepare)
                    actual = native.prepare_coefficients(*prepare)
                    for left, right in zip(expected[:3], actual[:3]):
                        assert_array_equal(right, left)
                    self.assertEqual(actual[3], expected[3])
                    self.assertEqual(actual[4], expected[4])

    def test_transport_update_is_bitwise_identical(self):
        rng = np.random.default_rng(12)
        for config in self.CONFIGS:
            for trial in range(3):
                with self.subTest(uniform=config.grid_stretch_ratio == 1., trial=trial):
                    state, transport, prepare = self.inputs(rng, config)
                    advection, diffusion, absorption, transport_max, _ = kernel.prepare_coefficients(*prepare)
                    grid = state.grid
                    dt = .9/transport_max
                    args = (state.ne.ravel(order="F"), transport._gas_flat, transport._centered,
                            *grid.face_ids, grid.low, grid.high, transport.low_gas, transport.interior,
                            grid.area, transport._volume, advection, diffusion, absorption,
                            grid.boundary_kind, transport._boundary_sources, grid.dr, grid.dz, grid.rh, dt)
                    expected = kernel.transport_update(*args)
                    actual = native.transport_update(*args)
                    assert_array_equal(actual[0], expected[0])
                    assert_array_equal(actual[1], expected[1])

    def test_nonfinite_velocity_raises(self):
        rng = np.random.default_rng(13)
        _, _, prepare = self.inputs(rng, self.CONFIGS[0])
        speed = prepare[0].copy()
        speed[5] = np.inf
        with self.assertRaises(FloatingPointError):
            native.prepare_coefficients(speed, *prepare[1:])


@unittest.skipUnless(native.available(), "C++ core not built (cpp/build.ps1)")
class MultigridTests(unittest.TestCase):
    """マルチグリッド前処理付き CG を、同じ行列の直接解（spsolve）と突き合わせる。"""

    def system(self, config):
        state = initialize_simulation(config)
        gas = state.gas_mask.copy()
        gas[:6, 40:44] = False  # 電極に見立てた非気体セル
        gas[30:, 55:] = False
        poisson = PoissonSolver(state.grid, gas, config)
        grid = state.grid
        low, high = grid.adjacent(gas)
        conductance = grid.area/grid.distances(gas)*(low & high)
        return grid, gas, poisson, conductance

    def check(self, config, volume_term):
        grid, gas, poisson, conductance = self.system(config)
        diagonal = poisson.diagonal*grid.volume + np.where(gas, volume_term*grid.volume, 0.)
        matrix = grid.conductance_matrix(conductance, diagonal.ravel(order="F"))
        mg = native.Multigrid(grid, conductance, diagonal, gas, poisson.boundary_rate)
        self.assertGreater(mg.levels, 2)
        rng = np.random.default_rng(21)
        x = rng.standard_normal(grid.n_cells)
        assert_allclose(mg.apply(x), matrix @ x, rtol=1e-13, atol=1e-13*np.abs(matrix @ x).max())
        rhs = np.where(gas, rng.standard_normal(grid.shape), 0.).ravel(order="F")*grid.volume.ravel(order="F")
        expected = spsolve(matrix.tocsc(), rhs)
        for smoother in (0, 1, 2):
            with self.subTest(smoother=smoother):
                mg.configure(smoother=smoother)
                actual = mg.solve(rhs, tolerance=1e-11, max_iterations=500)
                self.assertLessEqual(mg.residual, 1e-11)
                if smoother == 0:  # z 線と r 線の併用は伸張格子でも反復数が増えない
                    self.assertLessEqual(mg.iterations, 15)
                assert_allclose(actual, expected, atol=1e-8*np.abs(expected).max())
        # 解を初期値に渡せば反復しない
        mg.solve(rhs, expected, tolerance=1e-8)
        self.assertEqual(mg.iterations, 0)

    def test_poisson_on_stretched_grid_matches_direct_solve(self):
        self.check(stretched(nr=48, nz=64, radial_uniform_cells=20, axial_uniform_cells=(20, 44)), 0.)

    def test_helmholtz_on_uniform_grid_matches_direct_solve(self):
        self.check(stretched(nr=48, nz=64, grid_stretch_ratio=1., radial_uniform_cells=None,
                             axial_uniform_cells=None), 4e8)

    def test_zero_rhs_returns_zero(self):
        grid, gas, poisson, conductance = self.system(stretched(nr=48, nz=64, radial_uniform_cells=20,
                                                                axial_uniform_cells=(20, 44)))
        mg = native.Multigrid(grid, conductance, poisson.diagonal*grid.volume, gas)
        assert_array_equal(mg.solve(np.zeros(grid.n_cells), np.ones(grid.n_cells)), 0.)

    def test_nonfinite_rhs_is_reported(self):
        # 最大値の計算が NaN を無視すると、NaN の解を「収束」として返してしまう。
        grid, gas, poisson, conductance = self.system(stretched(nr=48, nz=64, radial_uniform_cells=20,
                                                                axial_uniform_cells=(20, 44)))
        mg = native.Multigrid(grid, conductance, poisson.diagonal*grid.volume, gas)
        rhs = np.where(gas, 1., 0.).ravel(order="F")*grid.volume.ravel(order="F")
        rhs[100] = np.nan
        with self.assertRaises(FloatingPointError):
            mg.solve(rhs)

    def test_unreachable_tolerance_keeps_best_solution(self):
        # 丸め誤差より厳しい許容値では柔軟 CG の漸化式が崩れて残差が増え続ける。最良の解から出直し、
        # 収束しなくても発散した解ではなく最良の解と有限の残差を残して失敗を報告する。
        config = stretched(nr=48, nz=64, radial_uniform_cells=20, axial_uniform_cells=(20, 44))
        grid, gas, poisson, conductance = self.system(config)
        diagonal = poisson.diagonal*grid.volume
        matrix = grid.conductance_matrix(conductance, diagonal.ravel(order="F"))
        mg = native.Multigrid(grid, conductance, diagonal, gas, poisson.boundary_rate)
        rng = np.random.default_rng(5)
        rhs = np.where(gas, rng.standard_normal(grid.shape), 0.).ravel(order="F")*grid.volume.ravel(order="F")
        expected = spsolve(matrix.tocsc(), rhs)
        with self.assertRaises(RuntimeError):
            mg.solve(rhs, tolerance=1e-30, max_iterations=400)
        self.assertTrue(np.isfinite(mg.residual))
        self.assertLessEqual(mg.residual, 1e-12)


if __name__ == "__main__":
    unittest.main()
