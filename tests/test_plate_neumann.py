"""接地平板での荷電粒子の法線勾配0境界（plate_species_neumann）の検証。

一様な電子密度 n0 を一様な軸方向速度で動かし、拡散は0にする。
- 平板から離れる向き（+z）: 法線勾配0では平板の外から n0 が流れ込み、平板に接するセルは n0 のまま。
  吸収境界では流入がなく、そのセルの密度が減る。
- 平板へ向かう向き（-z）: どちらの境界も v·n の流出で、結果は一致する。
- 負イオンも同じで、平板から離れる向きに動くとき法線勾配0では平板の外から補われる。
"""
import unittest

import numpy as np

from streamer_drift_diffusion import SimulationConfig, initialize_simulation
from streamer_drift_diffusion.transport import ElectronTransport

SPEED, WIDTH, N0 = 1e5, 1e-5, 1e15


def column(neumann, speed, **changes):
    config = SimulationConfig(nr=3, nz=12, delta=WIDTH, electrode_gap=1., voltage=0., nmax=0.,
                              background_ionization=0., electron_diffusion=0., **changes)
    state = initialize_simulation(config)
    transport = ElectronTransport(state, config.delta, plate_neumann=neumann,
                                  gas_density=2.5e25 if changes else None)
    state.ne[:] = N0*state.gas_mask
    state.vex[:] = 0.
    state.vey[:] = speed
    state.de[:] = 0.
    return state, transport


def run(neumann, speed, steps=20):
    state, transport = column(neumann, speed)
    dt = .2*WIDTH/abs(speed)
    transport.prepare(state)
    losses = np.zeros(3)
    for _ in range(steps):
        losses += transport.step(state, dt, prepared=True)
    return state, transport, losses, dt


class PlateNeumannTests(unittest.TestCase):
    def test_only_plate_faces_change(self):
        state, transport = column(True, SPEED)
        grid = state.grid
        faces = transport._plate_faces
        self.assertEqual(faces.size, grid.shape[0])
        self.assertTrue(np.all(grid.boundary_kind[faces] == 1))
        self.assertFalse(np.any(np.isin(faces, transport._absorbing)))

    def test_inflow_keeps_plate_cell(self):
        state, transport, losses, dt = run(True, SPEED)
        np.testing.assert_allclose(state.ne[:, 0], N0, rtol=1e-12)
        # 平板からの流入は負の流出として数える（2π r Δr v n0 Δt を足し合わせたもの）。
        grid = state.grid
        expected = -2*np.pi*float((grid.rh*grid.dr).sum())*SPEED*N0*dt*20
        self.assertAlmostEqual(losses[1]/expected, 1., places=10)
        absorbing, _, absorbing_losses, _ = run(False, SPEED)
        self.assertLess(float(absorbing.ne[:, 0].max()), .5*N0)
        self.assertEqual(absorbing_losses[1], 0.)

    def test_outflow_matches_absorbing(self):
        neumann, _, losses, _ = run(True, -SPEED)
        absorbing, _, absorbing_losses, _ = run(False, -SPEED)
        np.testing.assert_allclose(neumann.ne, absorbing.ne, rtol=1e-12)
        np.testing.assert_allclose(losses, absorbing_losses, rtol=1e-12)
        self.assertGreater(losses[1], 0.)

    def test_negative_ions_flow_in_from_plate(self):
        for neumann in (True, False):
            state, transport = column(neumann, 0., negative_ion_mobility=2e-4)
            state.o2m[:] = N0*state.gas_mask
            state.er_face[:] = 0.
            state.ez_face[:] = -100.     # [Td] 負イオンは -E の向き（+z、平板から離れる）に動く
            transport.prepare(state)
            dt = .2*transport.ion_limit
            for _ in range(10):
                transport.step(state, dt, prepared=True)
            with self.subTest(neumann=neumann):
                if neumann:
                    np.testing.assert_allclose(state.o2m[:, 0], N0, rtol=1e-12)
                else:
                    self.assertLess(float(state.o2m[:, 0].max()), .8*N0)


if __name__ == "__main__":
    unittest.main()
