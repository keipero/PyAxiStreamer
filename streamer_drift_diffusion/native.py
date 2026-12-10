"""C++ 計算核（cpp/ でビルドする streamer_native.dll）を ctypes で呼ぶ。

ビルド:  powershell -ExecutionPolicy Bypass -File cpp/build.ps1
ライブラリがなければ available() は False を返し、Python 版（Numba）がそのまま使われる。
各関数は対応する Python 版と同じ引数・戻り値にしてあり、テストで突き合わせられる。
"""
import ctypes
import os
from pathlib import Path

import numpy as np

_NAMES = {"nt": "streamer_native.dll", "posix": "libstreamer_native.so"}
_LIBRARY = None
_ERRORS = {1: FloatingPointError, 2: ValueError, 3: RuntimeError}

_I = ctypes.c_int64
_D = ctypes.c_double
_P = ctypes.c_void_p


def library_path():
    """ビルド済みライブラリの場所。環境変数 STREAMER_NATIVE で上書きできる。"""
    override = os.environ.get("STREAMER_NATIVE")
    if override:
        return Path(override)
    return Path(__file__).with_name("_native") / _NAMES.get(os.name, "libstreamer_native.so")


def _load():
    global _LIBRARY
    if _LIBRARY is None:
        path = library_path()
        if not path.exists():
            raise OSError(f"C++ core not built: {path} (run cpp/build.ps1)")
        library = ctypes.CDLL(str(path))
        for name, argtypes in _SIGNATURES.items():
            function = getattr(library, name)
            function.argtypes = argtypes
            function.restype = _RESTYPES.get(name, ctypes.c_int)
        _LIBRARY = library
    return _LIBRARY


def available():
    """C++ 計算核を読み込めれば True。"""
    try:
        _load()
    except OSError:
        return False
    return True


def _call(name, *args, message=""):
    status = getattr(_load(), name)(*args)
    if status:
        raise _ERRORS.get(status, RuntimeError)(f"{name} failed{': ' + message if message else ''}")


def _f64(array):
    """C 連続の float64 配列（必要ならコピー）とそのポインタ。"""
    array = np.ascontiguousarray(array, dtype=np.float64)
    return array, array.ctypes.data


def _i64(array):
    array = np.ascontiguousarray(array, dtype=np.int64)
    return array, array.ctypes.data


def _u8(array):
    array = np.ascontiguousarray(array, dtype=np.uint8)
    return array, array.ctypes.data


class _Keep:
    """ctypes 呼出し中に一時配列が解放されないよう参照を保持する。"""

    def __init__(self):
        self.arrays = []

    def __call__(self, converted):
        self.arrays.append(converted[0])
        return converted[1]


def prepare_coefficients(speed, coefficient, gas, radial, axial, low, high,
                         low_gas, high_gas, interior, area, volume, distance, gain):
    """_transport_kernel.prepare_coefficients と同じ入出力の C++ 版。"""
    keep = _Keep()
    n_faces = speed.size
    nr, nz = radial.shape[0] - 1, radial.shape[1]
    advection, diffusion, absorption = (np.empty(n_faces) for _ in range(3))
    transport_max, diffusion_max = _D(), _D()
    _call("sn_transport_prepare", nr, nz, n_faces,
          keep(_f64(speed)), keep(_f64(coefficient)), keep(_u8(gas)),
          keep(_i64(radial)), keep(_i64(axial)), keep(_i64(low)), keep(_i64(high)),
          keep(_u8(low_gas)), keep(_u8(high_gas)), keep(_u8(interior)),
          keep(_f64(area)), keep(_f64(volume)), keep(_f64(distance)), keep(_f64(gain)),
          advection.ctypes.data, diffusion.ctypes.data, absorption.ctypes.data,
          ctypes.byref(transport_max), ctypes.byref(diffusion_max),
          message="nonfinite transport face coefficients")
    return advection, diffusion, absorption, transport_max.value, diffusion_max.value


def transport_update(old, gas, centered, radial, axial, low, high, low_gas,
                     interior, area, volume, advection, diffusion, absorption,
                     boundary_kind, boundary_sources, width_r, width_z, rh, dt):
    """_transport_kernel.transport_update と同じ入出力の C++ 版。"""
    keep = _Keep()
    nr, nz = radial.shape[0] - 1, radial.shape[1]
    out, losses = np.empty(old.size), np.empty(3)
    _call("sn_transport_update", nr, nz, area.size, axial.size,
          keep(_f64(old)), keep(_u8(gas)), keep(_u8(centered)),
          keep(_i64(radial)), keep(_i64(axial)), keep(_i64(low)), keep(_i64(high)),
          keep(_u8(low_gas)), keep(_u8(interior)), keep(_f64(area)), keep(_f64(volume)),
          keep(_f64(advection)), keep(_f64(diffusion)), keep(_f64(absorption)),
          keep(_i64(boundary_kind)), keep(_i64(boundary_sources)),
          keep(_f64(width_r)), keep(_f64(width_z)), keep(_f64(rh)), float(dt),
          out.ctypes.data, losses.ctypes.data,
          message="nonfinite transport solution or boundary loss")
    return out, losses


def split_boundary_rates(grid, rates):
    """面ごとの境界係数を、各セルの r 方向分・z 方向分の和（Fortran 順の 1 次元配列）に分ける。"""
    radial, axial = grid.face_ids
    only_r = np.zeros(grid.n_faces)
    only_r[radial] = rates[radial]
    only_z = np.zeros(grid.n_faces)
    only_z[axial] = rates[axial]
    return (grid.sum_faces(only_r).ravel(order="F"), grid.sum_faces(only_z).ravel(order="F"))


class Multigrid:
    """grid.conductance_matrix(conductance, diagonal) と同じ行列を、マルチグリッド前処理付き CG で解く。

    conductance は面ごとの結合（気体間面以外は 0）、diagonal は全セル分の「結合を含まない対角」。
    active でないセルは結合を持たない対角だけの行として扱い、粗格子補正から外す。
    boundary_rates（面ごとの境界係数）を渡すと、粗格子の境界項を方向ごとに幾何的に縮める。
    diagonal のうち境界項以外の残りは体積項（Helmholtz の κ²V）として扱う。
    """

    def __init__(self, grid, conductance, diagonal, active, boundary_rates=None, *,
                 rediscretize=True, bilinear=True):
        nr, nz = grid.shape
        radial, axial = grid.face_ids
        conductance = np.asarray(conductance, dtype=np.float64)
        self._cr = np.ascontiguousarray(conductance[radial[1:-1]].ravel(order="F"))
        self._cz = np.ascontiguousarray(conductance[axial[:, 1:-1]].ravel(order="F"))
        self._diagonal = np.ascontiguousarray(np.asarray(diagonal, dtype=np.float64).ravel(order="F"))
        self._active = np.ascontiguousarray(np.asarray(active).ravel(order="F"), dtype=np.uint8)
        self._r_faces = np.ascontiguousarray(grid.r_faces, dtype=np.float64)
        self._z_faces = np.ascontiguousarray(grid.z_faces, dtype=np.float64)
        if boundary_rates is None:
            self._boundary = None
            pointers = (None, None)
        else:
            self._boundary = tuple(np.ascontiguousarray(b) for b in split_boundary_rates(grid, boundary_rates))
            pointers = tuple(b.ctypes.data for b in self._boundary)
        self.shape = (nr, nz)
        self._handle = _load().sn_mg_create(
            nr, nz, self._cr.ctypes.data, self._cz.ctypes.data, self._diagonal.ctypes.data,
            self._active.ctypes.data, self._r_faces.ctypes.data, self._z_faces.ctypes.data,
            *pointers, int(bool(rediscretize)), int(bool(bilinear)))
        if not self._handle:
            raise MemoryError("failed to build the multigrid hierarchy")
        self.levels = _load().sn_mg_configure(self._handle, 1, 1, 0)
        self.iterations, self.residual = 0, 0.

    def configure(self, pre_sweeps=1, post_sweeps=1, smoother=0):
        """平滑化の回数と種類（0: z線+r線, 1: z線のみ, 2: 赤黒点）。"""
        self.levels = _load().sn_mg_configure(self._handle, int(pre_sweeps), int(post_sweeps), int(smoother))

    def solve(self, rhs, x=None, *, tolerance=1e-10, max_iterations=500):
        """セル番号（Fortran 順）の 1 次元配列 rhs に対する解を返す。x は初期値（上書きしない）。"""
        rhs = np.ascontiguousarray(rhs, dtype=np.float64)
        x = np.zeros_like(rhs) if x is None else np.array(x, dtype=np.float64, copy=True)
        iterations, residual = ctypes.c_int(), _D()
        status = _load().sn_mg_solve(self._handle, rhs.ctypes.data, x.ctypes.data, float(tolerance),
                                     int(max_iterations), ctypes.byref(iterations), ctypes.byref(residual))
        self.iterations, self.residual = iterations.value, residual.value
        if status:
            raise _ERRORS.get(status, RuntimeError)(
                f"multigrid CG failed after {self.iterations} iterations (residual {self.residual:.3e})")
        return x

    def apply(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        y = np.empty_like(x)
        _load().sn_mg_apply(self._handle, x.ctypes.data, y.ctypes.data)
        return y

    def __del__(self):
        handle, self._handle = getattr(self, "_handle", None), None
        if handle and _LIBRARY is not None:
            _LIBRARY.sn_mg_destroy(handle)


_RESTYPES = {"sn_mg_create": ctypes.c_void_p, "sn_mg_destroy": None}

_SIGNATURES = {
    "sn_mg_create": [_I, _I, _P, _P, _P, _P, _P, _P, _P, _P, ctypes.c_int, ctypes.c_int],
    "sn_mg_destroy": [_P],
    "sn_mg_configure": [_P, ctypes.c_int, ctypes.c_int, ctypes.c_int],
    "sn_mg_solve": [_P, _P, _P, _D, ctypes.c_int, _P, _P],
    "sn_mg_apply": [_P, _P, _P],
    "sn_transport_prepare": [_I, _I, _I] + [_P]*14 + [_P]*5,
    "sn_transport_update": [_I, _I, _I, _I] + [_P]*19 + [_D, _P, _P],
}
