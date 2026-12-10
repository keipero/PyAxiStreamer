"""針の切断セル（electrode_cut_cell）の検証。

空間電荷のない双曲線針－平板の電位は解析解 hyperbolic_curve() に一致する（外端の境界値も同じ解析解）。
階段近似（半セル距離）では針先付近の誤差が格子幅に比例してしか減らないが、切断セルでは
誤差が大幅に小さく、格子を半分にすると半分未満になる。
"""
import unittest

import numpy as np

from streamer_drift_diffusion import SimulationConfig, initialize_simulation
from streamer_drift_diffusion.electrostatics import electrode_face_distances, hyperbolic_curve

VOLTAGE = 1000.


def tip_error(delta, cut):
    config = SimulationConfig(nr=int(round(1.6e-3/delta)), nz=int(round(1.4e-3/delta)), delta=delta,
                              electrode_gap=1e-3, cathode_radius=2e-4, voltage=VOLTAGE, nmax=0.,
                              background_ionization=0., electrode_cut_cell=cut, t_end=0.)
    state = initialize_simulation(config)
    grid = state.grid
    phi = state.poisson.solve(np.zeros(grid.shape), VOLTAGE)
    exact = np.array([[hyperbolic_curve(VOLTAGE, config.cathode_radius, config.electrode_gap, r, z)
                       for z in grid.zh] for r in grid.rh])
    near = state.gas_mask & (grid.rh[:, None]**2 + (grid.zh[None, :] - 1e-3)**2 < (4e-4)**2)
    return float(np.abs(phi - exact)[near].max())


class CutCellTests(unittest.TestCase):
    def test_potential_matches_analytic_solution(self):
        staircase = tip_error(20e-6, False)
        coarse, fine = tip_error(20e-6, True), tip_error(10e-6, True)
        self.assertLess(coarse, staircase/5)
        self.assertLess(fine, .5*coarse)
        self.assertLess(fine, 1e-3*VOLTAGE)

    def test_only_electrode_faces_change(self):
        config = SimulationConfig(nr=20, nz=16, delta=5e-5, electrode_gap=6e-4, cathode_radius=1e-4,
                                  electrode_cut_cell=True, t_end=0.)
        state = initialize_simulation(config)
        grid, gas = state.grid, state.gas_mask
        cut, half = electrode_face_distances(grid, gas, config), grid.distances(gas)
        low, high = grid.adjacent(gas)
        electrode = (low ^ high) & grid.valid_low & grid.valid_high
        np.testing.assert_array_equal(cut[~electrode], half[~electrode])
        self.assertTrue(np.any(cut[electrode] != half[electrode]))
        span = 2*half[electrode]
        self.assertTrue(np.all((cut[electrode] >= .01*span*(1 - 1e-12)) & (cut[electrode] <= span*(1 + 1e-12))))
        np.testing.assert_array_equal(state.poisson.distance, cut)


if __name__ == "__main__":
    unittest.main()
