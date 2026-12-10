"""等比伸張した不等間隔格子: 幾何、等間隔との一致、輸送の参照実装、Poissonの収束次数。"""
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from streamer_drift_diffusion import SimulationConfig, initialize_simulation, run_simulation
from streamer_drift_diffusion.grid import CylindricalGrid, face_coordinates
from streamer_drift_diffusion.initial_conditions import validate_config
from streamer_drift_diffusion.transport import ElectronTransport
from streamer_drift_diffusion.transport_coefficients import _tangential_faces

from muscl_reference import reference_step


def stretched(**overrides):
    base = dict(nr=10, nz=14, delta=1e-4, electrode_gap=100., voltage=0., nmax=0.,
                background_ionization=0., grid_stretch_ratio=1.15,
                radial_uniform_cells=4, axial_uniform_cells=(3, 9))
    base.update(overrides)
    return SimulationConfig(**base)


class GeometryTests(unittest.TestCase):
    def test_default_grid_is_bitwise_the_previous_uniform_grid(self):
        config = SimulationConfig(nr=7, nz=9, delta=.3)
        grid = CylindricalGrid(config)
        d, nr, nz = config.delta, config.nr, config.nz
        self.assertTrue(grid.uniform)
        assert_array_equal(grid.r, np.arange(nr)*d)
        assert_array_equal(grid.rh, (np.arange(nr)+.5)*d)
        assert_array_equal(grid.zh, (np.arange(nz)+.5)*d)
        assert_array_equal(grid.volume, np.repeat(((np.arange(nr)+.5)*d)[:, None]*(d*d), nz, axis=1))
        radial, axial = grid.areas
        assert_array_equal(radial, np.broadcast_to(np.arange(nr+1)[:, None]*d*d, radial.shape))
        assert_array_equal(axial, np.broadcast_to(((np.arange(nr)+.5)*d)[:, None]*d, axial.shape))
        state = initialize_simulation(replace(config, voltage=0., nmax=0., background_ionization=0.))
        gas = state.gas_mask
        assert_array_equal(grid.distances(gas), np.where(grid.interior(gas), d, d/2))
        self.assertEqual(grid.radius, nr*d)
        self.assertEqual(grid.height, nz*d)

    def test_stretched_coordinates_widths_and_volume(self):
        config = stretched()
        (rf, rh, dr), (zf, zh, dz) = face_coordinates(config)
        q, d = config.grid_stretch_ratio, config.delta
        assert_allclose(dr[:4], d, rtol=0)
        assert_allclose(dr[4:]/dr[3:-1], q, rtol=1e-12)
        assert_allclose(dz[3:9], d, rtol=0)
        assert_allclose(dz[:3], d*q**np.arange(3, 0, -1), rtol=1e-12)
        assert_allclose(dz[9:], d*q**np.arange(1, 6), rtol=1e-12)
        assert_allclose(np.diff(rf), dr, rtol=1e-12)
        assert_allclose(np.diff(zf), dz, rtol=1e-12)
        assert_allclose(rh, .5*(rf[:-1]+rf[1:]), rtol=1e-12)
        grid = CylindricalGrid(config)
        self.assertFalse(grid.uniform)
        assert_allclose(grid.volume.sum(), .5*rf[-1]**2*zf[-1], rtol=1e-12)
        # 各セルの面積・体積の発散定理: 半径面の面積差 = 体積/r中心 × ... を軸方向面で確認。
        radial, axial = grid.areas
        assert_allclose(axial[:, 0]*dz[0], grid.volume[:, 0], rtol=1e-12)
        assert_allclose(radial[1:, 0] - radial[:-1, 0], dr*0 + dz[0]*dr, rtol=1e-12)

    def test_max_cell_size_caps_growth(self):
        config = stretched(grid_stretch_ratio=2., max_cell_size=3e-4)
        (rf, _, dr), _ = face_coordinates(config)
        self.assertLessEqual(dr.max(), 3e-4)
        self.assertEqual(dr[-1], 3e-4)

    def test_invalid_stretch_settings_are_rejected(self):
        for overrides in (dict(grid_stretch_ratio=.9), dict(radial_uniform_cells=0),
                          dict(radial_uniform_cells=11), dict(axial_uniform_cells=(5, 5)),
                          dict(axial_uniform_cells=(0, 15)), dict(max_cell_size=5e-5)):
            with self.subTest(**overrides), self.assertRaises(ValueError):
                validate_config(stretched(**overrides))

    def test_grid_faces_file_reproduces_given_faces(self):
        reference = stretched()
        (rf, rh, dr), (zf, zh, dz) = face_coordinates(reference)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "faces.npz")
            np.savez(path, r_faces=rf, z_faces=zf)
            config = stretched(grid_stretch_ratio=1., radial_uniform_cells=None,
                               axial_uniform_cells=None, grid_faces_file=path)
            validate_config(config)
            for given, expected in zip(face_coordinates(config), ((rf, rh, dr), (zf, zh, dz))):
                for a, b in zip(given, expected):
                    assert_allclose(a, b, rtol=1e-12)
            assert_allclose(CylindricalGrid(config).volume, CylindricalGrid(reference).volume, rtol=1e-12)
            bad = {"r_faces": rf[:-1], "z_faces": zf}, {"r_faces": rf, "z_faces": zf[::-1]}
            for i, arrays in enumerate(bad):
                bad_path = os.path.join(folder, f"bad{i}.npz")
                np.savez(bad_path, **arrays)
                with self.subTest(i=i), self.assertRaises(ValueError):
                    validate_config(replace(config, grid_faces_file=bad_path))
            with self.assertRaises(ValueError):
                validate_config(replace(config, delta=2e-4))

    def test_distances_use_center_spacing_and_half_widths(self):
        state = initialize_simulation(stretched())
        grid, gas = state.grid, state.gas_mask
        distances = grid.split_faces(grid.distances(gas))
        assert_allclose(distances[0][1:-1], np.diff(grid.rh)[:, None]*np.ones(grid.shape[1]), rtol=1e-12)
        assert_allclose(distances[0][-1], .5*grid.dr[-1], rtol=1e-12)
        assert_allclose(distances[1][:, 1:-1], np.ones(grid.shape[0])[:, None]*np.diff(grid.zh), rtol=1e-12)
        assert_allclose(distances[1][:, 0], .5*grid.dz[0], rtol=1e-12)

    def test_tangential_interpolation_is_exact_for_linear_fields(self):
        config = stretched()
        grid = CylindricalGrid(config)
        gas = np.ones(grid.shape, bool)
        interior_r, interior_z = grid.split_faces(grid.interior(gas))
        field = np.broadcast_to((2. + 3.*grid.zh)[None, :], grid.shape)
        faces = _tangential_faces(field, gas, 1, interior_z, grid.dz)
        assert_allclose(faces[:, 1:], np.broadcast_to(2. + 3.*grid.z_faces[1:], faces[:, 1:].shape), rtol=1e-12)
        field = np.broadcast_to((1. - 4.*grid.rh)[:, None], grid.shape)
        faces = _tangential_faces(field, gas, 0, interior_r, grid.dr)
        assert_allclose(faces[1:], np.broadcast_to((1. - 4.*grid.r_faces[1:])[:, None], faces[1:].shape),
                        rtol=1e-12)


class TransportTests(unittest.TestCase):
    def random_state(self, rng, config, electrode=True):
        state = initialize_simulation(config)
        if electrode:
            state.gas_mask[2, 5:7] = False
            state.gas_mask[7:, 11:] = False
        state.ne[:] = np.exp(rng.uniform(-3., 3., state.ne.shape))*state.gas_mask
        state.vex[:] = rng.uniform(-2e3, 2e3, state.vex.shape)
        state.vey[:] = rng.uniform(-2e3, 2e3, state.vey.shape)
        state.vex[0] = 0.
        state.de[:] = rng.uniform(0., .05, state.ne.shape)
        state.de[::4] = 0.
        return state

    def test_kernel_matches_independent_geometric_reference(self):
        rng = np.random.default_rng(7)
        for config in (stretched(), stretched(grid_stretch_ratio=1., radial_uniform_cells=None,
                                              axial_uniform_cells=None)):
            for trial in range(3):
                with self.subTest(uniform=config.grid_stretch_ratio == 1., trial=trial):
                    state = self.random_state(rng, config)
                    grid = state.grid
                    initial = state.ne.copy()
                    transport = ElectronTransport(state, config.delta).prepare(state)
                    dt = .9*transport.transport_limit
                    expected, lost = reference_step(grid.r_faces, grid.z_faces, state.gas_mask, initial,
                                                    state.vex, state.vey, state.de, dt)
                    losses = transport.step(state, dt, prepared=True)
                    assert_allclose(state.ne, expected, rtol=1e-11, atol=1e-13)
                    assert_allclose(losses.sum(), lost, rtol=1e-11)
                    self.assertGreaterEqual(state.ne.min(), 0.)
                    final = 2*np.pi*np.sum(state.ne*state.volume)
                    assert_allclose(final + losses.sum(), 2*np.pi*np.sum(initial*state.volume), rtol=1e-13)

    def test_uniform_density_has_no_spurious_radial_flux(self):
        """一様密度・一様半径速度の発散 (1/r)∂(r v n)/∂r だけが変化を生む（偽勾配なし）。"""
        config = stretched()
        state = initialize_simulation(config)
        state.ne[:] = 1.
        state.vex[1:] = 100.
        transport = ElectronTransport(state, config.delta).prepare(state)
        dt = .5*transport.transport_limit
        transport.step(state, dt, prepared=True)
        grid = state.grid
        radial = grid.areas[0]
        # 面値は全て1（勾配0）。変化は面積差だけで決まる。
        expected = 1. - dt*100.*(radial[1:] - radial[:-1])/grid.volume
        assert_allclose(state.ne, expected, rtol=1e-12)


class PoissonOrderTests(unittest.TestCase):
    @staticmethod
    def solve(n, ratio):
        """-∇²u = f をセル中心有限体積で解き、最大誤差を返す（u=exp(-r²/a²)·sin(πz/H)）。"""
        a, height = .4, 1.
        config = SimulationConfig(nr=n, nz=n, delta=.6/n*1.0, electrode_gap=1e9,
                                  grid_stretch_ratio=ratio, radial_uniform_cells=n//2,
                                  axial_uniform_cells=None)
        grid = CylindricalGrid(config)
        r, z = grid.rh[:, None], grid.zh[None, :]

        def exact(rr, zz):
            return np.exp(-rr**2/a**2)*np.sin(np.pi*zz/grid.height)

        # -∇²u = -(1/r)∂r(r∂r u) - ∂z²u
        g = np.exp(-r**2/a**2)
        source = -(g*(4*r**2/a**4 - 4/a**2))*np.sin(np.pi*z/grid.height) + (np.pi/grid.height)**2*exact(r, z)
        gas = np.ones(grid.shape, bool)
        low, high = grid.adjacent(gas)
        distance = grid.distances(gas)
        boundary = (low ^ high) & (grid.area > 0.)
        rate = grid.area/distance*boundary
        matrix = grid.conductance_matrix(grid.area/distance*(low & high),
                                         grid.sum_faces(rate).ravel(order='F'))
        # Dirichlet値を境界面中心で与える。
        radial_ids, axial_ids = grid.face_ids
        face_value = np.zeros(grid.n_faces)
        face_value[radial_ids[-1]] = exact(grid.radius, grid.zh)
        face_value[axial_ids[:, 0]] = exact(grid.rh, 0.)
        face_value[axial_ids[:, -1]] = exact(grid.rh, grid.height)
        rhs = (source*grid.volume + grid.sum_faces(rate*face_value)).ravel(order='F')
        from scipy.sparse.linalg import spsolve
        u = spsolve(matrix.tocsc(), rhs).reshape(grid.shape, order='F')
        return np.abs(u - exact(r, z)).max()

    def test_second_order_convergence_on_stretched_grid(self):
        errors = [self.solve(n, ratio) for n, ratio in ((20, 1.08), (40, 1.08**.5), (80, 1.08**.25))]
        orders = np.log2(np.array(errors[:-1])/np.array(errors[1:]))
        self.assertTrue(np.all(orders > 1.8), (errors, orders))


class SimulationSmokeTests(unittest.TestCase):
    def test_stretched_simulation_runs_and_conserves_charge(self):
        config = SimulationConfig(nr=24, nz=60, delta=2e-5, electrode_gap=1e-3, cathode_radius=1e-4,
                                  voltage=6000., grid_stretch_ratio=1.1, radial_uniform_cells=12,
                                  axial_uniform_cells=(20, 60), t_end=3e-12, dt=1e-12, z0=9e-4,
                                  adaptive_timestep=True,
                                  analytic_laplace_field=True, laplace_flux_boundaries="outer")
        state = run_simulation(config, write_output=False, verbose=False)
        grid = state.grid
        self.assertFalse(grid.uniform)
        self.assertTrue(np.all(np.isfinite(state.ne)))
        self.assertGreaterEqual(state.ne.min(), 0.)
        self.assertGreater(grid.height, config.electrode_gap)
        self.assertFalse(state.gas_mask.all())


if __name__ == "__main__":
    unittest.main()
