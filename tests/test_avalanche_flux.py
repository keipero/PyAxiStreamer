"""吸収面のなだれ係数（electrode_avalanche_flux）の検証。

電極に接するセルだけで電子が電離（頻度 ν）し、下から一様な密度 n0 の電子が速度 v で電極へ流れ込む
一次元の定常問題を解く。セル幅 Δ に対して x = νΔ/v = 3（α·Δ = 3 > 1）。
- 係数ありでは、輸送→反応の分割で解いた離散の定常解に収束する。刻み a = vΔt/Δ、b = νΔt で
  n = a(1+b)n0/(1-(1+b)(1-a g))。Δt → 0 でこれは厳密解 n0 (e^x - 1)/x（電極への流束 v n0 e^x）になる。
- 従来の一次風上の流出 v·n では定常解がなく、セルの密度が増え続ける。
"""
import unittest

import numpy as np

from streamer_drift_diffusion import SimulationConfig, initialize_simulation
from streamer_drift_diffusion.transport import ElectronTransport, avalanche_factor, electron_frequency

SPEED, WIDTH, X, N0 = 1e5, 1e-5, 3., 1e15


def column(avalanche):
    config = SimulationConfig(nr=3, nz=12, delta=WIDTH, electrode_gap=1., voltage=0., nmax=0.,
                              background_ionization=0., electron_diffusion=0.)
    state = initialize_simulation(config)
    state.gas_mask[:, 10:] = False          # 上の2段を電極にする（j = 9 が電極に接するセル）
    transport = ElectronTransport(state, config.delta, avalanche_flux=avalanche)
    state.ne[:] = N0*state.gas_mask
    state.vex[:] = 0.
    state.vey[:] = SPEED                    # 電極（+z）へ向かう
    state.de[:] = 0.
    nu = X*SPEED/WIDTH
    gas = state.n2 + state.o2
    state.k1[:] = 0.
    state.k1[:, 9] = nu/gas[:, 9]
    if state.k1_o2 is not None:
        state.k1_o2[:] = state.k1
    state.k2[:] = 0.
    state.k3[:] = 0.
    return state, transport, nu


def run(avalanche, steps, dt):
    state, transport, nu = column(avalanche)
    transport.prepare(state)
    for _ in range(steps):
        losses = transport.step(state, dt, prepared=True)
        state.ne[:, 9] += dt*nu*state.ne[:, 9]   # 反応（陽的、本体と同じ）
        state.ne[:, 0] = N0                      # 下端の流入密度を固定
    return state, transport, losses, nu


class AvalancheFluxTests(unittest.TestCase):
    def test_frequency_matches_ionization_rate(self):
        state, _, nu = column(True)
        np.testing.assert_allclose(electron_frequency(state)[:, 9], nu, rtol=1e-12)
        self.assertEqual(float(np.abs(electron_frequency(state)[:, :9]).max()), 0.)

    def test_factor_limits(self):
        self.assertAlmostEqual(float(avalanche_factor(0.)), 1.)
        self.assertAlmostEqual(float(avalanche_factor(40.)), 40., places=10)
        self.assertLess(float(avalanche_factor(-60.)), 1e-19)

    def test_converges_to_split_steady_state(self):
        dt = 2e-12
        state, transport, losses, nu = run(True, 6000, dt)
        self.assertLess(dt, transport.transport_limit)
        g = float(avalanche_factor(X))
        a, b = SPEED*dt/WIDTH, nu*dt
        expected = a*(1 + b)*N0/(1 - (1 + b)*(1 - a*g))
        np.testing.assert_allclose(state.ne[:, 9], expected, rtol=1e-9)
        np.testing.assert_allclose(state.ne[:, 1:9], N0, rtol=1e-12)
        grid = state.grid
        top = grid.face_ids[1][:, 10]
        wall = 2*np.pi*SPEED*g*grid.area[top].sum()*expected   # 刻みの初めの密度で流出
        self.assertAlmostEqual(losses[0]/dt/wall, 1., delta=1e-9)

    def test_split_steady_state_tends_to_exact(self):
        g = float(avalanche_factor(X))
        exact = np.expm1(X)/X
        for dt, tolerance in ((1e-13, 2e-1), (1e-15, 2e-3), (1e-17, 2e-5)):
            a, b = SPEED*dt/WIDTH, X*SPEED/WIDTH*dt
            self.assertAlmostEqual(a*(1 + b)/(1 - (1 + b)*(1 - a*g))/exact, 1., delta=tolerance)

    def test_first_order_outflow_grows_without_bound(self):
        state, _, _, _ = run(False, 2000, 2e-12)
        self.assertGreater(float(state.ne[:, 9].min()), 1e3*N0)

    def test_gain_only_on_outflow_faces(self):
        state, transport, _ = column(True)
        transport.prepare(state)
        changed = np.flatnonzero(transport.boundary_gain != 1.)
        np.testing.assert_array_equal(np.sort(changed), np.sort(state.grid.face_ids[1][:, 10]))
        np.testing.assert_allclose(transport.boundary_gain[changed], avalanche_factor(X), rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
