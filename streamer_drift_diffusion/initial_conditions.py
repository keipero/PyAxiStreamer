"""設定検査、独立した配列確保、電荷中性のGaussian初期分布。"""
from dataclasses import fields
import math
from numbers import Integral, Real

import numpy as np

from .simulation_types import SimulationConfig, SimulationState, molecular_density
from .grid import initialize_grid, load_grid_faces
from .kinetics import DENSITY_NAMES
from .electrostatics import PoissonSolver
from .voltage_waveforms import validate_impulse_parameters
from .transport_coefficients import calculate_transport_coefficients


def validate_config(config):
    """初期化と時間発展に使う主要な設定値の範囲を検査する。

    Parameters
    ----------
    config : SimulationConfig
        格子数、時間刻み、初期分布の幅、
        電圧モード、Poisson求解条件などを保持する計算設定。

    Returns
    -------
    None
        検査に成功した場合、そのまま呼び出し元へ戻る。

    Raises
    ------
    ValueError
        nr・nzが2以上の整数でない場合。boolも指定できない。
        voltage_modeがdc・impulse以外、またはvoltageが有限でない場合。
        delta、temperature、sr0、sz0、cathode_radius、dt、
        gas_constant、vacuum_permittivity、poisson_tolerance、electrode_gapは、
        いずれも有限かつ正である必要がある。
        impulseモードでは、振幅と時間倍率が
        validate_impulse_parameters()の条件を満たさない場合も送出する。

    Notes
    -----
    設定値は変更しない。両モード共通でvalidate_time_config()により、
    時計・刻み設定・背景供給・ガス組成比も検査する。

    Examples
    --------
    >>> from streamer_drift_diffusion import SimulationConfig
    >>> validate_config(SimulationConfig(nr=2, nz=3, t_end=0.))
    """
    for name, minimum in (("nr", 2), ("nz", 2)):
        value = getattr(config, name)
        if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if config.voltage_mode not in ("dc", "impulse"):
        raise ValueError("voltage_mode must be dc or impulse")
    if not math.isfinite(config.voltage):
        raise ValueError("voltage must be finite")
    diffusion = config.electron_diffusion
    if (not isinstance(diffusion, Real) or isinstance(diffusion, bool)
            or not math.isfinite(diffusion) or diffusion < 0):
        raise ValueError("electron_diffusion must be finite and nonnegative [m^2/s]")
    cfl = config.dt_cfl_number
    if not isinstance(cfl, Real) or isinstance(cfl, bool) or not 0 < cfl <= 1:
        raise ValueError("dt_cfl_number must be in (0, 1]")
    # Python版で追加: 幅ゼロ・無効な反復条件による計算不能を初期化時に検出。
    for name in ("delta", "temperature", "sr0", "sz0", "cathode_radius", "dt",
                 "gas_constant", "vacuum_permittivity", "poisson_tolerance", "photoionization_tolerance",
                 "electrode_gap"):
        value = getattr(config, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if config.voltage_mode == "impulse":
        validate_impulse_parameters(config)
    from .timestepping import validate_time_config
    validate_time_config(config)
    efficiency = config.photoionization_efficiency
    if not isinstance(efficiency, Real) or isinstance(efficiency, bool) or not 0. < efficiency <= 1.:
        raise ValueError("photoionization_efficiency must be in (0, 1]")
    if min(config.nitrogen_fraction, config.oxygen_fraction) <= 0.:
        raise ValueError("Helmholtz photoionization requires both N2 and O2")
    if config.laplace_flux_boundaries not in ("none", "outer", "outer_and_top"):
        raise ValueError("laplace_flux_boundaries must be none, outer or outer_and_top")
    if config.flux_neumann_boundaries and config.laplace_flux_boundaries != "none":
        raise ValueError("flux_neumann_boundaries and laplace_flux_boundaries are exclusive")
    if config.flux_neumann_boundaries and config.analytic_laplace_field:
        raise ValueError("flux_neumann_boundaries and analytic_laplace_field are exclusive")
    if not 0 < config.electrode_cut_cell_minimum <= 1:
        raise ValueError("electrode_cut_cell_minimum must be in (0, 1]")
    if config.electrode_shape not in ("hyperboloid", "rod", "coaxial"):
        raise ValueError("electrode_shape must be hyperboloid, rod or coaxial")
    if config.electrode_shape == "rod" and (config.analytic_laplace_field
                                            or config.laplace_flux_boundaries != "none"):
        raise ValueError("electrode_shape rod has no analytic Laplace field; "
                         "use analytic_laplace_field=False and laplace_flux_boundaries='none'")
    protrusion, length = config.rod_protrusion_radius, config.rod_protrusion_length
    if not (math.isfinite(protrusion) and math.isfinite(length) and protrusion >= 0 and length >= 0):
        raise ValueError("rod_protrusion_radius and rod_protrusion_length must be finite and nonnegative [m]")
    if protrusion > 0 and (config.electrode_shape != "rod" or protrusion >= config.cathode_radius or length <= 0):
        raise ValueError("rod_protrusion_radius needs electrode_shape rod, a radius below cathode_radius "
                         "and a positive rod_protrusion_length")
    if protrusion == 0 and length > 0:
        raise ValueError("rod_protrusion_length needs a positive rod_protrusion_radius")
    if config.electrode_shape == "coaxial" and (config.analytic_laplace_field or config.flux_neumann_boundaries
                                                or config.laplace_flux_boundaries != "none"):
        raise ValueError("electrode_shape coaxial fixes its own boundaries; use analytic_laplace_field=False, "
                         "flux_neumann_boundaries=False and laplace_flux_boundaries='none'")
    ratio = config.grid_stretch_ratio
    if not isinstance(ratio, Real) or isinstance(ratio, bool) or not math.isfinite(ratio) or ratio < 1.:
        raise ValueError("grid_stretch_ratio must be finite and >= 1")
    cells = config.radial_uniform_cells
    if cells is not None and (isinstance(cells, bool) or int(cells) != cells or not 1 <= cells <= config.nr):
        raise ValueError("radial_uniform_cells must be an integer in [1, nr]")
    band = config.axial_uniform_cells
    if band is not None:
        if (len(band) != 2 or any(isinstance(k, bool) or int(k) != k for k in band)
                or not 0 <= band[0] < band[1] <= config.nz):
            raise ValueError("axial_uniform_cells must be (start, stop) with 0 <= start < stop <= nz")
    cap = config.max_cell_size
    if cap is not None and (not math.isfinite(cap) or cap < config.delta):
        raise ValueError("max_cell_size must be finite and >= delta [m]")
    if config.grid_faces_file is not None:
        r_faces, z_faces = load_grid_faces(config.grid_faces_file)
        for name, faces, count in (("r_faces", r_faces, config.nr), ("z_faces", z_faces, config.nz)):
            if faces.shape != (count + 1,) or faces[0] != 0. or not np.all(np.diff(faces) > 0.):
                raise ValueError(f"grid_faces_file {name} must start at 0, increase and have length {count + 1}")
        smallest = min(np.diff(r_faces).min(), np.diff(z_faces).min())
        if not math.isclose(smallest, config.delta, rel_tol=1e-6):
            raise ValueError(f"delta must equal the smallest cell width in grid_faces_file ({smallest:.6g} m)")
    uniform = config.initial_uniform_density
    if not isinstance(uniform, Real) or isinstance(uniform, bool) or not math.isfinite(uniform) or uniform < 0.:
        raise ValueError("initial_uniform_density must be finite and nonnegative [m^-3]")
    buffer = config.reaction_buffer_height
    if not isinstance(buffer, Real) or isinstance(buffer, bool) or not math.isfinite(buffer) or buffer < 0.:
        raise ValueError("reaction_buffer_height must be finite and nonnegative [m]")
    contact = config.electrode_contact_radius
    if contact is not None and (not math.isfinite(contact) or contact < 0.):
        raise ValueError("electrode_contact_radius must be finite and nonnegative [m]")
    for name in ("positive_ion_mobility", "negative_ion_mobility"):
        value = getattr(config, name)
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value) or value < 0.:
            raise ValueError(f"{name} must be finite and nonnegative [m^2/(V s)]")


def initialize_simulation(config=None):
    """共有格子・電極マスク・Poisson行列・初期粒子分布を生成する。

    Parameters
    ----------
    config : SimulationConfig, optional
        Noneなら既定値。計算条件はここに集約。

    Returns
    -------
    SimulationState
        シミュレーションごとに独立した状態。座標等は1次元、
        密度・電位・中心電場等は(nr,nz)。半径面の電場・速度・移動度は
        (nr+1,nz)、軸方向面は(nr,nz+1)。electron_lossesは長さ3。

    Raises
    ------
    ValueError
        不正設定、または気体セルのない格子。

    Notes
    -----
    共有格子上のPoisson行列と境界電位を初期化する。phiはPoissonSolver.potentialと同じ配列。
    初期phiと電場は0。時間発展時に総電位を直接求解する。
    初期の中性粒子・電荷中性Gaussian・背景供給は気体セルに限定する。
    電極内の全密度と累積流出電子数は0。gas_maskはbool、他はfloat64。

    Examples
    --------
    >>> from streamer_drift_diffusion import SimulationConfig
    >>> config = SimulationConfig(nr=2, nz=3, t_end=0.)
    >>> state = initialize_simulation(config)
    >>> state.ne.shape, state.vex.shape, state.vey.shape
    ((2, 3), (3, 3), (2, 4))
    """
    config = SimulationConfig() if config is None else config
    validate_config(config)
    arrays = initialize_grid(config)
    if not np.any(arrays['gas_mask']):
        raise ValueError("grid contains no gas cells; check electrode_gap, cathode_radius and delta")
    for name in ("er_face", "vex", "mobility_r"):
        arrays[name] = np.zeros((config.nr + 1, config.nz), dtype=np.float64)
    for name in ("ez_face", "vey", "mobility_z"):
        arrays[name] = np.zeros((config.nr, config.nz + 1), dtype=np.float64)
    arrays['poisson'] = PoissonSolver(arrays['grid'], arrays['gas_mask'], config)
    arrays['phi'] = arrays['poisson'].potential
    arrays['radial_boundary'] = arrays['poisson'].radial_boundary
    arrays['upper_boundary'] = arrays['poisson'].upper_boundary
    arrays['chemistry'] = None
    from .photoionization import PhotoionizationSolver
    arrays['photoionization'] = PhotoionizationSolver(arrays['grid'], arrays['gas_mask'], config)
    arrays['k1_o2'] = None
    arrays['reaction_rates'] = None
    if config.chemistry_table is not None:
        from .plasma_chemistry import load_reaction_table
        arrays['chemistry'] = load_reaction_table(config.chemistry_table, config)
        arrays['k1_o2'] = np.zeros(arrays['gas_mask'].shape)
        table = arrays['chemistry']
        if table.mechanism is not None and table.mechanism.tabulated:
            arrays['reaction_rates'] = np.zeros((table.rates.shape[1], *arrays['gas_mask'].shape))
    mechanism = None if arrays['chemistry'] is None else arrays['chemistry'].mechanism
    extra = () if mechanism is None or not mechanism.tabulated else mechanism.density_names[len(DENSITY_NAMES):]
    arrays['extra_species'] = {name: np.zeros((config.nr, config.nz)) for name in extra}
    charges = {"ne": -1, "n2p": 1, "o2p": 1, "om": -1, "o2m": -1} if mechanism is None else mechanism.charges
    arrays['ion_mobilities'] = tuple(
        (name, charge, config.positive_ion_mobility if charge > 0 else config.negative_ion_mobility)
        for name, charge in charges.items()
        if name != "ne" and (config.positive_ion_mobility if charge > 0 else config.negative_ion_mobility) > 0.)
    arrays['reaction_mask'] = arrays['gas_mask'] & (
        arrays['zh'][None, :] < arrays['grid'].height - config.reaction_buffer_height)
    for field in fields(SimulationState):
        if field.name not in arrays:
            arrays[field.name] = np.zeros((config.nr, config.nz), dtype=np.float64)
    state = SimulationState(**arrays)
    r, z = state.rh[:, None], state.zh[None, :]
    # 初期電子・イオン　初期分布をGaussianで生成し、局所的な電荷中性を保つ
    gaussian = np.exp(-(r * r) / (2 * config.sr0 * config.sr0)
                      - ((z - config.z0) * (z - config.z0)) / (2 * config.sz0 * config.sz0))
    mol = molecular_density(config)
    state.n2[:] = config.nitrogen_fraction * mol * state.gas_mask
    state.o2[:] = config.oxygen_fraction * mol * state.gas_mask
    seed = config.nmax * gaussian + config.initial_uniform_density
    state.n2p[:] = config.nitrogen_fraction * seed * state.gas_mask
    state.o2p[:] = config.oxygen_fraction * seed * state.gas_mask
    state.ne[:] = state.n2p + state.o2p
    calculate_transport_coefficients(state, config)
    return state
