"""半球の先端を持つ円柱電極（electrode_shape="rod"）の検証。

円柱電極には解析的な電位がないので、外周・上端を法線電場0にして総電位を数値で解く。
- 電極のセルは、半球（中心 z = gap + R）と、その上の半径 R の円柱の内部に限る。
- 双曲面（既定）の気体マスクは従来の式と同じ。
- 外周・上端の法線電場は0で、電位は 0 と印加電圧の間（最大値原理）、軸上で単調。
- 切断セルでは軸上の電位が格子幅を半分にしてもほとんど変わらず、階段近似の細かい格子の値に近い。
- 解析Laplace電場とは併用できない。
"""
from dataclasses import replace
import unittest

import numpy as np

from streamer_drift_diffusion import SimulationConfig, initialize_simulation
from streamer_drift_diffusion.electrostatics import (calculate_charge_density, calculate_electric_field,
                                                     calculate_potential, electrode_face_distances)

VOLTAGE = 1000.


def rod_config(delta=5e-5, **changes):
    options = dict(nr=int(round(1.6e-3/delta)), nz=int(round(2e-3/delta)), delta=delta, electrode_gap=1e-3,
                   cathode_radius=2e-4, electrode_shape="rod", voltage=VOLTAGE, nmax=0.,
                   background_ionization=0., t_end=0.)
    options.update(changes)
    return SimulationConfig(**options)


def axis_potential(delta, cut, z=0.9e-3):
    state = initialize_simulation(rod_config(delta, electrode_cut_cell=cut))
    phi = state.poisson.solve(np.zeros(state.grid.shape), VOLTAGE)
    return float(np.interp(z, state.grid.zh, phi[0]))


class RodElectrodeTests(unittest.TestCase):
    def test_gas_mask(self):
        config = rod_config()
        state = initialize_simulation(config)
        r, z = state.grid.rh[:, None], state.grid.zh[None, :]
        center, radius = config.electrode_gap + config.cathode_radius, config.cathode_radius
        metal = (r**2 + (z - center)**2 <= radius**2) | ((z >= center) & (r <= radius))
        np.testing.assert_array_equal(state.gas_mask, ~metal)
        # 円柱は上端まで続き、その外側は気体。
        self.assertTrue(np.all(~state.gas_mask[state.grid.rh < radius, -1]))
        self.assertTrue(np.all(state.gas_mask[state.grid.rh > radius, -1]))

    def test_hyperboloid_mask_unchanged(self):
        config = SimulationConfig(nr=20, nz=30, delta=5e-5, electrode_gap=1e-3, cathode_radius=2e-4, t_end=0.)
        state = initialize_simulation(config)
        r, z = state.grid.rh[:, None], state.grid.zh[None, :]
        old = (z/config.electrode_gap)**2 - r**2/(config.cathode_radius*config.electrode_gap) < 1.
        np.testing.assert_array_equal(state.gas_mask, old)

    def test_insulating_outer_boundaries(self):
        config = rod_config()
        state = initialize_simulation(config)
        calculate_charge_density(state, config)
        voltage = calculate_potential(state, config, verbose=False)
        calculate_electric_field(state, config, voltage=voltage)
        gas = state.gas_mask
        np.testing.assert_array_equal(state.er_face[-1], 0.)
        np.testing.assert_array_equal(state.ez_face[:, -1], 0.)
        self.assertTrue(np.all(state.phi[~gas] == VOLTAGE))
        self.assertTrue(np.all((state.phi[gas] > 0.) & (state.phi[gas] < VOLTAGE)))
        below = gas[0]
        self.assertTrue(np.all(np.diff(state.phi[0, below]) > 0.))
        # 平板（z = 0）の法線電場は下向き（正の電極から接地へ）。
        self.assertTrue(np.all(state.ez_face[:, 0] < 0.))

    def test_cut_cell_convergence(self):
        coarse, fine = axis_potential(2e-5, True), axis_potential(1e-5, True)
        staircase = axis_potential(1e-5, False)
        self.assertLess(abs(fine - coarse), 1e-3*VOLTAGE)
        self.assertLess(abs(staircase - fine), 5e-3*VOLTAGE)

    def test_cut_cell_distances(self):
        config = rod_config(electrode_cut_cell=True)
        state = initialize_simulation(config)
        grid, gas = state.grid, state.gas_mask
        cut = electrode_face_distances(grid, gas, config)
        # 軸に最も近い列で先端の直下の面は、気体セル中心から、その列の中心の半径 r での
        # 半球の表面 z = gap + R - sqrt(R² - r²) までの距離。
        top = np.flatnonzero(gas[0])[-1]
        face = grid.face_ids[1][0, top + 1]
        radius = config.cathode_radius
        surface = config.electrode_gap + radius - np.sqrt(radius**2 - grid.rh[0]**2)
        self.assertAlmostEqual(cut[face], surface - grid.zh[top], delta=1e-15)
        # 円柱の側面に接する半径面は、気体セル中心から r = R までの距離。
        row = grid.shape[1] - 1
        column = np.flatnonzero(gas[:, row])[0]
        face = grid.face_ids[0][column, row]
        self.assertAlmostEqual(cut[face], grid.rh[column] - config.cathode_radius, delta=1e-15)

    def test_cut_cell_minimum(self):
        # 下限を上げると表面に近い面の距離だけが伸び（下限1では中心間隔そのもの）、短くなる面はない。
        config = rod_config(electrode_cut_cell=True)
        state = initialize_simulation(config)
        grid, gas = state.grid, state.gas_mask
        loose = electrode_face_distances(grid, gas, config)
        tight = electrode_face_distances(grid, gas, replace(config, electrode_cut_cell_minimum=1.))
        self.assertTrue((tight >= loose).all())
        changed = tight != loose
        self.assertTrue(changed.any())
        self.assertTrue((tight[changed] <= 2*grid.distances(gas)[changed] + 1e-15).all())
        with self.assertRaises(ValueError):
            initialize_simulation(replace(config, electrode_cut_cell_minimum=0.))

    def test_protrusion_mask_and_cut_cells(self):
        # 突起（半径 p、長さ L）: 本体は L だけ上がり、先端は z = gap のまま。
        p, length = 6e-5, 2e-4
        config = rod_config(1e-5, electrode_cut_cell=True, rod_protrusion_radius=p, rod_protrusion_length=length)
        state = initialize_simulation(config)
        grid, gas = state.grid, state.gas_mask
        r, z = grid.rh[:, None], grid.zh[None, :]
        b, radius = config.electrode_gap, config.cathode_radius
        center, tip = b + length + radius, b + p
        metal = ((r**2 + (z - center)**2 <= radius**2) | ((z >= center) & (r <= radius))
                 | (r**2 + (z - tip)**2 <= p**2) | ((z >= tip) & (r <= p)))
        np.testing.assert_array_equal(gas, ~metal)
        cut = electrode_face_distances(grid, gas, config)
        # 軸の直下の面は突起の半球まで、突起と本体の間の高さの半径面は r = p まで。
        top = np.flatnonzero(gas[0])[-1]
        surface = tip - np.sqrt(p**2 - grid.rh[0]**2)
        self.assertAlmostEqual(cut[grid.face_ids[1][0, top + 1]], surface - grid.zh[top], delta=1e-15)
        row = int(np.argmin(abs(grid.zh - (b + 1.5e-4))))
        column = np.flatnonzero(gas[:, row])[0]
        self.assertAlmostEqual(cut[grid.face_ids[0][column, row]], grid.rh[column] - p, delta=1e-15)
        # 突起の先では電場が強まる（突起なしより先端直下の電位勾配が大きい）。
        plain = initialize_simulation(rod_config(1e-5, electrode_cut_cell=True))
        phi = state.poisson.solve(np.zeros(grid.shape), VOLTAGE)
        phi0 = plain.poisson.solve(np.zeros(plain.grid.shape), VOLTAGE)
        z1 = b - 2e-5
        slope = lambda g, f: (VOLTAGE - np.interp(z1, g.zh, f[0]))/(b - z1)
        self.assertGreater(slope(grid, phi), 1.5*slope(plain.grid, phi0))

    def test_validation(self):
        with self.assertRaises(ValueError):
            initialize_simulation(rod_config(rod_protrusion_radius=3e-4, rod_protrusion_length=1e-4))
        with self.assertRaises(ValueError):
            initialize_simulation(rod_config(rod_protrusion_radius=5e-5))
        with self.assertRaises(ValueError):
            initialize_simulation(rod_config(rod_protrusion_length=1e-4))
        with self.assertRaises(ValueError):
            initialize_simulation(SimulationConfig(nr=20, nz=30, delta=5e-5, electrode_gap=1e-3, t_end=0.,
                                                   rod_protrusion_radius=5e-5, rod_protrusion_length=1e-4))
        with self.assertRaises(ValueError):
            initialize_simulation(rod_config(analytic_laplace_field=True))
        with self.assertRaises(ValueError):
            initialize_simulation(rod_config(laplace_flux_boundaries="outer"))
        with self.assertRaises(ValueError):
            initialize_simulation(replace(rod_config(), electrode_shape="cone"))


if __name__ == "__main__":
    unittest.main()
