"""C++ エンジン（cpp/src/engine.cpp）を時間ループから使う。

設定 native_core = true で run_simulation がこのエンジンを使う。状態配列は C++ 側が正本を持ち、
1 ステップごとに prepare（電場・係数・光電離・刻み上限）と advance（輸送・反応・再試行）を呼ぶ。
SimulationState の配列は sync() を呼んだとき（出力時刻と失敗時）だけ更新される。

Python 版との違い:
  * Poisson と光電離の Helmholtz は LU ではなくマルチグリッド前処理付き CG で解く。
    停止条件は Python 版の残差検査と同じ max|b - A x| <= tol * max|b|。
  * Poisson の初期値は直近 3 回の解の時間外挿。
対応するのは表形式（schema 4）の化学機構だけ。
"""
import ctypes
import math

import numpy as np

from . import native
from .electrostatics import boundary_values
from .simulation_types import molecular_density
from .timestepping import TimestepError, select_timestep

_P = ctypes.c_void_p
_D = ctypes.c_double
_I = ctypes.c_int64
_SIGNATURES = {
    "sn_engine_create": ([], _P),
    "sn_engine_destroy": ([_P], None),
    "sn_engine_message": ([_P], ctypes.c_char_p),
    "sn_engine_set_scalar": ([_P, ctypes.c_char_p, _D], ctypes.c_int),
    "sn_engine_set_array": ([_P, ctypes.c_char_p, ctypes.c_int, _P, _I], ctypes.c_int),
    "sn_engine_initialize": ([_P], ctypes.c_int),
    "sn_engine_load_densities": ([_P, _P], ctypes.c_int),
    "sn_engine_prepare": ([_P, _D, _D, _D, _P], ctypes.c_int),
    "sn_engine_advance": ([_P, _D, ctypes.c_int, _D, _P], ctypes.c_int),
    "sn_engine_diagnostics": ([_P, _P], ctypes.c_int),
    "sn_engine_output_size": ([_P, ctypes.c_char_p, _P], ctypes.c_int),
    "sn_engine_output": ([_P, ctypes.c_char_p, _P], ctypes.c_int),
}
_ERRORS = {1: FloatingPointError, 2: ValueError, 3: RuntimeError, 4: RuntimeError, 5: TimestepError}
_library = None


def _lib():
    global _library
    if _library is None:
        library = native._load()
        for name, (argtypes, restype) in _SIGNATURES.items():
            function = getattr(library, name)
            function.argtypes = argtypes
            function.restype = restype
        _library = library
    return _library


def _flat(values):
    """(nr, nz) のセル配列を Fortran 順の 1 次元配列にする。"""
    return np.asarray(values).ravel(order="F")


def mechanism_arrays(mechanism, n_species):
    """MassActionMechanism から反応次数・正味の化学量論（反応×種）と光電離の重みを作る。"""
    n_reactions = len(mechanism._factors)
    orders = np.zeros((n_reactions, n_species), dtype=np.int64)
    for reaction, factors in enumerate(mechanism._factors):
        for species, power in factors:
            orders[reaction, species] = power
    net = np.zeros((n_reactions, n_species), dtype=np.int64)
    for species, changes in enumerate(mechanism._changes):
        for reaction, change in changes:
            net[reaction, species] = change
    weights = np.zeros(n_reactions)
    for reaction, weight in mechanism._photoionizing:
        weights[reaction] = weight
    analytic = np.zeros(n_reactions, dtype=np.uint8)
    parameters = np.zeros((n_reactions, 3))
    for reaction, values in mechanism.analytic_rates:
        analytic[reaction] = 1
        parameters[reaction] = values
    return orders, net, weights, analytic, parameters


class NativeEngine:
    """C++ エンジンの所有者。state と config から静的な配列を渡して初期化する。"""

    def __init__(self, state, config, transport):
        if state.reaction_rates is None or state.chemistry is None or state.chemistry.swarm is None:
            raise ValueError("native_core requires a schema-4 chemistry table (chemistry_table)")
        self.state, self.config = state, config
        self._handle = _lib().sn_engine_create()
        if not self._handle:
            raise MemoryError("failed to create the native engine")
        grid, gas, poisson = state.grid, state.gas_mask, state.poisson
        photo = state.photoionization
        table = state.chemistry
        mechanism = table.mechanism
        names = state.density_names
        self.names = names
        n_species = len(names)
        low_gas, high_gas = grid.adjacent(gas)
        interior, boundary = low_gas & high_gas, low_gas ^ high_gas
        distance = grid.distances(gas)
        density = molecular_density(config)
        split = bool(poisson.analytic_laplace_field)
        orders, net, weights, analytic, parameters = mechanism_arrays(mechanism, n_species)
        charges = mechanism.charges
        ion_mobility = np.zeros(n_species)
        for name, charge, mobility in state.ion_mobilities:
            ion_mobility[names.index(name)] = math.copysign(mobility, charge)
        open_faces = boundary & (grid.boundary_kind == 2) & ~grid.mirror_faces
        conductance = grid.area/distance
        scalars = {
            "nr": grid.shape[0], "nz": grid.shape[1], "n_species": n_species,
            "n_reactions": len(orders), "scale": density*1e-21, "molecular_density": density,
            "e_over_eps": config.elementary_charge/config.vacuum_permittivity,
            "elementary_charge": config.elementary_charge, "split": float(split),
            "poisson_tolerance": config.poisson_tolerance,
            "photo_tolerance": config.photoionization_tolerance,
            "semi_implicit": float(config.semi_implicit_field),
            "background_ionization": config.background_ionization, "config_dt": config.dt,
            "nitrogen_fraction": config.nitrogen_fraction, "oxygen_fraction": config.oxygen_fraction,
            "chemistry_fraction": config.dt_chemistry_fraction,
            "photo_yield": photo._yield,
            "ion_field_scale": transport._ion_field_scale or 0.,
            "index_o2": names.index("o2"), "index_n2p": names.index("n2p"), "index_o2p": names.index("o2p"),
            "avalanche_flux": float(transport.avalanche_flux),
        }
        zeros_cells, zeros_faces = np.zeros(grid.n_cells), np.zeros(grid.n_faces)
        arrays = {
            "volume": _flat(grid.volume), "area": grid.area, "distance": distance,
            "field_distance": poisson.distance,
            "low": grid.low, "high": grid.high, "gas": _flat(gas), "low_gas": low_gas,
            "high_gas": high_gas, "interior": interior, "reaction_mask": _flat(state.reaction_mask),
            "field_mask": (low_gas | high_gas) & (grid.area > 0.) & ~poisson.insulating_faces,
            "fixed_faces": poisson.flux_faces & (low_gas | high_gas),
            "centered": transport._centered.ravel(),
            "dr": grid.dr, "dz": grid.dz, "rh": grid.rh, "r_faces": grid.r_faces, "z_faces": grid.z_faces,
            "unit_boundary": boundary_values(poisson, 1.),
            "coefficient_area": transport._coefficient_area,
            "boundary_sources": transport._boundary_sources, "boundary_kind": grid.boundary_kind,
            "p_conductance": conductance*interior, "p_diagonal": _flat(poisson.diagonal*grid.volume),
            "p_boundary_rate": poisson.boundary_rate, "p_source": _flat(poisson.boundary_source),
            "p_flux_rate": grid.area*poisson.laplace_gradient*poisson.flux_faces,
            "laplace_cells": _flat(poisson.laplace_cells) if split else zeros_cells,
            "laplace_face_field": poisson.laplace_face_field if split else zeros_faces,
            "laplace_gradient": poisson.laplace_gradient,
            "table_field": table.field_td, "table_mobility": table.swarm[:, 0],
            "table_diffusion": table.swarm[:, 1], "table_rates": table.rates.ravel(),
            "exp_v1": parameters.ravel(), "analytic": analytic, "photo_weight": weights,
            "orders": orders.ravel(), "net": net.ravel(),
            "charges": np.array([charges.get(name, 0) for name in names], dtype=np.int64),
            "ion_mobility": ion_mobility,
            "photo_absorption": photo._absorption, "photo_amplitude": photo._weights,
            "photo_conductance": np.where(interior, conductance, 0.),
            "photo_wall_rate": np.where(boundary & ~open_faces & ~grid.mirror_faces, conductance, 0.),
            "photo_open_area": grid.area*open_faces,
            "densities": self._densities(), "electron_losses": state.electron_losses,
            "face_mobility": grid.pack_faces(state.mobility_r, state.mobility_z),
            "absorbing_faces": transport._absorbing, "absorbing_donor": transport._absorbing_donor,
            "absorbing_sign": transport._absorbing_sign, "absorbing_width": transport._absorbing_width,
            "plate_neumann": transport.plate_neumann,
        }
        for name, value in scalars.items():
            self._call("sn_engine_set_scalar", name.encode(), float(value))
        for name, values in arrays.items():
            self._set_array(name, values)
        self._call("sn_engine_initialize")
        self.poisson_iterations = self.photo_iterations = 0
        self._limits = None

    # --- 低水準 ---
    def _call(self, name, *args):
        status = getattr(_lib(), name)(self._handle, *args)
        if status:
            message = _lib().sn_engine_message(self._handle).decode("utf-8", "replace")
            raise _ERRORS.get(status, RuntimeError)(message)

    def _set_array(self, name, values):
        values = np.asarray(values)
        if values.dtype == bool or values.dtype == np.uint8:
            values, kind = np.ascontiguousarray(values, dtype=np.uint8), 2
        elif np.issubdtype(values.dtype, np.integer):
            values, kind = np.ascontiguousarray(values, dtype=np.int64), 1
        else:
            values, kind = np.ascontiguousarray(values, dtype=np.float64), 0
        self._call("sn_engine_set_array", name.encode(), kind, values.ctypes.data, values.size)

    def _densities(self):
        return np.concatenate([_flat(getattr(self.state, name)) for name in self.names])

    def output(self, name):
        """エンジンの配列（セルは Fortran 順、面は面番号順）のコピー。"""
        size = ctypes.c_int64()
        self._call("sn_engine_output_size", name.encode(), ctypes.byref(size))
        values = np.empty(size.value)
        self._call("sn_engine_output", name.encode(), values.ctypes.data)
        return values

    # --- 時間ループ ---
    def load_densities(self):
        """state の密度をエンジンへ写す（初期化後に state を書き換えた場合）。"""
        values = np.ascontiguousarray(self._densities())
        self._call("sn_engine_load_densities", values.ctypes.data)

    def prepare(self, time, voltage, implicit_dt=None):
        """prepare_step と timestep_limits の物理計算。刻みの上限を返す。

        implicit_dt は半陰的 Poisson の刻み（config.semi_implicit_field のとき）。None なら通常の Poisson。
        """
        out = np.zeros(6)
        step = 0. if implicit_dt is None else float(implicit_dt)
        self._call("sn_engine_prepare", float(time), float(voltage), step, out.ctypes.data)
        transport_limit, dielectric, chemistry, diffusion = map(float, out[:4])
        self.poisson_iterations, self.photo_iterations = int(out[4]), int(out[5])
        self._limits = (transport_limit, dielectric, chemistry, diffusion)
        return self._limits

    def limits(self):
        """timestep_limits と同じ規則で TimestepLimits を作る。"""
        config = self.config
        transport_limit, dielectric, chemistry, diffusion = self._limits
        return select_timestep({"cfl": config.dt_cfl_number*transport_limit, "dielectric": dielectric,
                                "chemistry": chemistry, "diffusion": diffusion}, config)

    def advance(self, dt):
        """advance_density と同じ。受理した刻みと再試行回数を返す。"""
        config = self.config
        retries = config.max_step_retries if config.adaptive_timestep else 0
        out = np.zeros(2)
        self._call("sn_engine_advance", float(dt), int(retries), float(config.dt_min), out.ctypes.data)
        return float(out[0]), int(out[1])

    def diagnostics(self):
        """履歴 1 行分: min_ne, max_ne, max|E|, 電子数, 電荷, 流出 3 成分。"""
        out = np.zeros(8)
        self._call("sn_engine_diagnostics", out.ctypes.data)
        return tuple(float(x) for x in out)

    def sync(self):
        """エンジンの状態を SimulationState の配列へ写す。"""
        state, grid = self.state, self.state.grid
        shape = grid.shape
        cells = lambda name: self.output(name).reshape(shape, order="F")
        densities = self.output("densities").reshape((len(self.names), *shape[::-1])).transpose(0, 2, 1)
        for name, values in zip(self.names, densities):
            getattr(state, name)[:] = values
        for name in ("phi", "rho", "ex", "ey", "abs_e", "de"):
            getattr(state, name)[:] = cells(name)
        state.photoionization.rate[:] = cells("photoionization")
        if state.poisson.analytic_laplace_field:
            state.poisson.space_charge_potential[:] = cells("space_charge_potential")
        for name, (radial, axial) in (("face_field", ("er_face", "ez_face")),
                                      ("face_mobility", ("mobility_r", "mobility_z")),
                                      ("face_velocity", ("vex", "vey"))):
            r_values, z_values = grid.split_faces(self.output(name))
            getattr(state, radial)[:] = r_values
            getattr(state, axial)[:] = z_values
        rates = self.output("reaction_rates").reshape((state.reaction_rates.shape[0], *shape[::-1]))
        state.reaction_rates[:] = rates.transpose(0, 2, 1)
        state.electron_losses[:] = self.diagnostics()[5:]

    def close(self):
        handle, self._handle = getattr(self, "_handle", None), None
        if handle and _library is not None:
            _library.sn_engine_destroy(handle)

    __del__ = close
