"""SciPy疎行列による総電位のPoisson求解、電荷源、換算電場。"""
import math
import numpy as np
from scipy.sparse.linalg import splu

from .simulation_types import molecular_density
from .voltage_waveforms import applied_voltage


def boundary_values(state, voltage):
    """電極・接地・外端に指定する面電位を作る。

    Parameters
    ----------
    state : SimulationState or PoissonSolver
        grid、radial_boundary、upper_boundaryを保持するオブジェクト。
    voltage : float
        現在の印加電圧 [V]。

    Returns
    -------
    ndarray, shape (nfaces,)
        共有メッシュ面番号順の境界電位 [V]。

    Notes
    -----
    電極はvoltage、接地は0 V、外周・上端は単位電圧応答×voltage。
    内部の気体－気体面や対称軸にも補助値を含むため、使用時は面分類・面積で有効面を選ぶ。

    Examples
    --------
    >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
    >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
    ...                           background_ionization=0., t_end=0.)
    >>> state = initialize_simulation(config)
    >>> values = boundary_values(state, 0.)
    >>> float(values.max())
    0.0
    """
    grid = state.grid
    result = np.full(grid.n_faces, voltage, dtype=float)
    result[grid.face_ids[0][-1]] = voltage*state.radial_boundary
    result[grid.face_ids[1][:, 0]] = 0.
    result[grid.face_ids[1][:, -1]] = voltage*state.upper_boundary
    return result


class PoissonSolver:
    """共有円筒格子上で総電位を直接解くPoissonソルバー。

    Parameters
    ----------
    grid : CylindricalGrid
        Poisson・電場・輸送が共有する円筒格子。
    gas : ndarray of bool, shape (nr, nz)
        気体True、電極False。初期化後の形状は固定する。
    config : SimulationConfig
        物理定数、電圧、時間刻み・安定条件を保持する設定。

    Attributes
    ----------
    potential : ndarray, shape (nr, nz)
        セル中心電位の正本 [V]。state.phiと同じ配列。
    matrix : scipy.sparse.csc_matrix
        面積・体積積分系の左辺行列。初期化時に一度だけ組む。
    radial_boundary, upper_boundary : ndarray
        外周・上端の単位印加電圧に対する電位応答 [V/V]。
    boundary_rate : ndarray, shape (nfaces,)
        気体に接する境界面のA/d [m]。2πを省略する。
    diagonal : ndarray, shape (nr, nz)
        境界対角係数 [m⁻²]。金属セルは独立固定式の係数。
    tolerance, residual : float
        許容値と直近のmax(abs(A*phi-b))/max(abs(b))。

    Notes
    -----
    方程式は -laplacian(phi)=rho。rhoは電荷密度/epsilon0 [V/m²]。
    気体間だけをgrid.conductance_matrix()で結合し、境界は共有の面積・半セル距離から対角項と源を作る。
    金属セルは気体から切り離した独立固定式で、大きな罰則係数を使わない。
    初回の求解でSciPy SuperLUの分解を作って保持し、以後は右辺だけを更新する。
    close()はLU分解を解放する。行列は保持し、次のsolve()で再分解できる。
    格子・電極形状・左辺係数は固定し、変更時には新しいPoissonSolverを作る。
    設定・気体マスクの検査はinitialize_simulation()が担当する。内部電極形状は求解中に変えない。

    Examples
    --------
    >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
    >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
    ...                           background_ionization=0., t_end=0.)
    >>> state = initialize_simulation(config)
    >>> solver = PoissonSolver(state.grid, state.gas_mask, config)
    >>> import numpy as np
    >>> answer = solver.solve(np.zeros(state.ne.shape), 0.)
    >>> float(answer.max())
    0.0
    """
    def __init__(self, grid, gas, config):
        """共有格子上に境界対角・境界源と左辺行列を準備する。

        Parameters
        ----------
        grid : CylindricalGrid
            Poisson・電場・輸送が共有する円筒格子。
        gas : ndarray of bool, shape (nr, nz)
            気体True、電極False。初期化後の形状は固定する。
        config : SimulationConfig
            物理定数、電圧、時間刻み・安定条件を保持する設定。

        Notes
        -----
        この時点では電位を求解しない。外端電位は双曲線電極の解析式から単位応答を作る。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
        >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
        ...                           background_ionization=0., t_end=0.)
        >>> state = initialize_simulation(config)
        >>> solver = PoissonSolver(state.grid, state.gas_mask, config)
        >>> solver.matrix.shape
        (6, 6)
        """
        self.grid, self.gas = grid, gas.copy()
        self.radial_boundary = np.array([hyperbolic_curve(1., config.cathode_radius,
            config.electrode_gap, grid.radius, z) for z in grid.zh])
        self.upper_boundary = np.array([hyperbolic_curve(1., config.cathode_radius,
            config.electrode_gap, r, grid.height) for r in grid.rh])
        low, high = grid.adjacent(gas)
        self.flux_neumann_boundaries = config.flux_neumann_boundaries
        self.laplace_flux_boundaries = config.laplace_flux_boundaries
        self.insulating_faces = np.zeros_like(low)
        # 法線電場を解析Laplace電場に固定する面と、その単位電圧当たりの外向き法線勾配 [1/m]。
        self.flux_faces = np.zeros_like(low)
        self.laplace_gradient = np.zeros(grid.n_faces)
        outer, top = grid.face_ids[0][-1], grid.face_ids[1][:, -1]
        if self.flux_neumann_boundaries:
            self.insulating_faces[outer] = True
            self.insulating_faces[top] = True
        if self.laplace_flux_boundaries != "none":
            radius, height = grid.radius, grid.height
            self.flux_faces[outer] = True
            self.laplace_gradient[outer] = [laplace_gradient(config, radius, z)[0] for z in grid.zh]
        if self.laplace_flux_boundaries == "outer_and_top":
            self.contact_radius = electrode_contact_radius(config, grid)
            self.flux_faces[top] = grid.rh > self.contact_radius
            self.laplace_gradient[top] = [laplace_gradient(config, r, height)[1] for r in grid.rh]
        # Komuro方式: 電場 = 解析Laplace電場 + 電極電位0で解いた空間電荷電場。
        self.analytic_laplace_field = config.analytic_laplace_field
        if self.analytic_laplace_field:
            self.laplace_cells = np.array([[laplace_potential(config, r, z) for z in grid.zh] for r in grid.rh])
            self.laplace_face_field = laplace_face_field(grid, low | high, config)
            self.space_charge_potential = np.zeros(grid.shape)
        self.boundary_rate = grid.area/grid.distances(gas)*(
            (low ^ high) & ~self.insulating_faces & ~self.flux_faces)
        self.diagonal = np.where(gas, grid.sum_faces(self.boundary_rate)/grid.volume, 1/grid.spacing**2)
        self.potential = np.zeros(grid.shape)
        self.matrix = grid.conductance_matrix(grid.area/grid.distances(gas)*(low & high),
                                              (self.diagonal*grid.volume).ravel(order='F'))
        self.tolerance = config.poisson_tolerance
        self._lu = None
        self.residual = 0.

    @property
    def boundary_source(self):
        """単位印加電圧に対するセルごとの境界源を返す。

        Returns
        -------
        ndarray, shape (nr, nz)
            印加電圧を掛ける前の境界源 [m⁻²]。金属は独立固定式の対角係数。

        Notes
        -----
        radial_boundary・upper_boundaryの現在値を参照して計算する。
        laplace_flux_boundariesでは、固定した法線勾配による面流束 A·∂φ_L/∂n も加える。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
        >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
        ...                           background_ionization=0., t_end=0.)
        >>> state = initialize_simulation(config)
        >>> state.poisson.boundary_source.shape
        (2, 3)
        """
        grid = self.grid
        faces = self.boundary_rate*boundary_values(self, 1.) + grid.area*self.laplace_gradient*self.flux_faces
        return np.where(self.gas, grid.sum_faces(faces)/grid.volume, self.diagonal)

    def solve(self, rho, voltage):
        """有限性と残差を検査し、指定した電荷源・電圧の総電位を返す。

        Parameters
        ----------
        rho : ndarray, shape (nr, nz)
            電荷密度/epsilon0 [V/m²]。有限値が必要で、金属セルの値は源に含めない。
        voltage : float
            電極の印加電圧 [V]。有限値を指定する。

        Returns
        -------
        ndarray, shape (nr, nz)
            potentialの正本とメモリを共有する解の2次元ビュー [V]。
            金属セルは指定電圧に揃える。求解をまたいで退避する値にはcopy()を使う。

        Raises
        ------
        RuntimeError
            非有限入力・右辺・解、分解・求解の失敗、または相対残差が許容値を超える場合。

        Notes
        -----
        初回だけ保持した行列をLU分解し、以後はその分解で直接解く。
        LUには初期推定が不要で、境界右辺に比べて小さい電荷変化も省略しない。
        残差の右辺が0の場合、分母下限にはnp.finfo(float).tinyを使う。
        potentialはstate.phiと同じ正本。残差異常・求解例外では求解前の電位へ復元し、LUを解放する。
        退避コピーはこの呼出し中だけ保持し、解を別の状態配列へコピーしない。
        analytic_laplace_fieldでは、電極・境界電圧0で空間電荷電位φ_pを解いて
        space_charge_potentialに保持し、potentialには φ_p + voltage·φ_L（金属はvoltage）を返す。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
        >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
        ...                           background_ionization=0., t_end=0.)
        >>> state = initialize_simulation(config)
        >>> import numpy as np
        >>> answer = state.poisson.solve(np.zeros(state.ne.shape), 0.)
        >>> float(answer.max())
        0.0
        >>> state.poisson.residual <= config.poisson_tolerance
        True
        """
        if not np.isfinite(voltage) or not np.all(np.isfinite(rho)):
            raise RuntimeError("nonfinite Poisson source or voltage")
        previous = self.potential.copy()
        boundary_voltage = 0. if self.analytic_laplace_field else voltage
        try:
            rhs = ((np.where(self.gas, rho, 0.) + boundary_voltage*self.boundary_source)*self.grid.volume).ravel(order='F')
            if not np.all(np.isfinite(rhs)):
                raise RuntimeError('nonfinite Poisson right-hand side')
            if self._lu is None:
                self._lu = splu(self.matrix)
            values = self._lu.solve(rhs)
            residual = self.matrix@values-rhs
            self.residual = float(np.max(np.abs(residual))/max(float(np.max(np.abs(rhs))), np.finfo(float).tiny))
            if not np.all(np.isfinite(values)) or not np.isfinite(self.residual) or self.residual > self.tolerance:
                raise RuntimeError(f"Poisson solve failed residual check: {self.residual:.6e}")
            self.potential[:] = values.reshape(self.grid.shape, order='F')
            if self.analytic_laplace_field:
                self.potential[~self.gas] = 0.
                self.space_charge_potential[:] = self.potential
                self.potential += voltage*self.laplace_cells
            self.potential[~self.gas] = voltage
        except Exception:
            self.potential[:] = previous
            self.close()
            raise
        return self.potential

    def close(self):
        """保持したLU分解を解放し、次の求解での再作成を許可する。

        Returns
        -------
        None
            電位・左辺行列を保持し、SciPy SuperLUへの参照だけを解除する。

        Notes
        -----
        複数回呼んでもよい。通常の時間ループは成功・失敗とも終了時に呼ぶ。
        単独利用では必要な求解が終わってから呼ぶ。未解放の分解もオブジェクトの破棄時に回収される。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
        >>> state = initialize_simulation(SimulationConfig(nr=2, nz=3, t_end=0.))
        >>> state.poisson.close()
        >>> _ = state.poisson.solve(state.rho, 0.)
        >>> state.poisson.close()
        """
        self._lu = None


def calculate_potential(state, config, *, verbose=True, time=0.0, waveform=None):
    """現在の電荷源と電圧波形から総電位を計算する。

    Parameters
    ----------
    state : SimulationState
        共有格子と計算配列。中心配列は(nr,nz)、面配列は方向別の全面形状。
    config : SimulationConfig
        物理定数、電圧、時間刻み・安定条件を保持する設定。
    verbose : bool, optional
        呼出側の表示設定。現在のLU求解は反復進捗を表示しない。
    time : float, optional
        電圧を評価する時刻 [s]。既定0。
    waveform : VoltageWaveform, optional
        読み込み済みのインパルス波形。Noneなら必要時に設定ファイルを読む。

    Returns
    -------
    float
        評価した印加電圧 [V]。state.phiを同じ時刻の解へ更新する。

    Raises
    ------
    RuntimeError
        Poisson求解の有限性・残差検査が失敗。
    ValueError
        波形・電圧モード・評価時刻が不正。
    OSError
        波形ファイルの読込みに失敗。

    Notes
    -----
    密度更新後に呼ぶ場合、calculate_charge_density()でstate.rhoを先に更新する。
    旧lphi/pphiの合成は行わない。

    Examples
    --------
    >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
    >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
    ...                           background_ionization=0., t_end=0.)
    >>> state = initialize_simulation(config)
    >>> calculate_charge_density(state, config)
    >>> calculate_potential(state, config, time=0., verbose=False)
    0.0
    >>> float(state.phi.max())
    0.0
    """
    voltage = applied_voltage(config, time, waveform=waveform)
    state.poisson.solve(state.rho, voltage)
    return voltage


def hyperbolic_curve(vele, cr, b, r, z):
    """双曲線電極と接地平面による基礎電位を1点で評価する。

    Parameters
    ----------
    vele : float
        双曲線電極の印加電圧 [V]。
    cr : float
        電極先端の曲率半径 [m]。正の値を指定する。
    b : float
        接地平面から電極先端までのギャップ長 [m]。
        正の値を指定する。
    r : float
        評価点の半径方向座標 [m]。
    z : float
        評価点の軸方向座標 [m]。接地平面をz=0とする。

    Returns
    -------
    float
        評価点の基礎電位 [V]。

    Notes
    -----
    a = sqrt(cr * b)とし、(z/b)^2 - (r/a)^2 >= 1の電極領域では
    veleを返す。それ以外のz=0では0を返し、気体領域では
    双曲線電極の解析式を使う。空間電荷の寄与は含まない。

    Examples
    --------
    >>> hyperbolic_curve(4000., 300e-6, 1e-3, 0., 0.)
    0.0
    >>> hyperbolic_curve(4000., 300e-6, 1e-3, 0., 1e-3)
    4000.0
    """
    a = math.sqrt(cr * b)
    if (z / b) ** 2 - (r / a) ** 2 >= 1:
        return vele
    if z == 0:
        return 0.0
    theta_i = math.atan2(a, b)
    q = math.sqrt(b * b + a * a)
    distance = r * r + z * z - q * q
    a2_squared = (-distance + math.sqrt(distance ** 2 - 4 * (-r * r * q * q))) / 2
    a2 = math.sqrt(a2_squared)
    b2 = math.sqrt(q * q - a2 * a2)
    theta = math.atan2(a2, b2)
    return vele * math.log(1 / math.tan(theta / 2)) / math.log(1 / math.tan(theta_i / 2))


def electrode_contact_radius(config, grid=None):
    """上端で電極電位に固定する軸付近の半径 [m] を返す。

    config.electrode_contact_radiusがNoneなら、上端の1セル上（gridを渡せば上端＋最上段のセル幅、
    省略時はz = (nz+1)*delta）で双曲線電極 (z/b)² - (r/a)² = 1 が持つ半径とする。

    >>> from streamer_drift_diffusion import SimulationConfig
    >>> config = SimulationConfig(nz=260, delta=50e-6, electrode_gap=13e-3, cathode_radius=300e-6)
    >>> round(electrode_contact_radius(config) * 1e6)
    173
    """
    if config.electrode_contact_radius is not None:
        return float(config.electrode_contact_radius)
    a = math.sqrt(config.cathode_radius*config.electrode_gap)
    if grid is None:
        height = (config.nz + 1)*config.delta / config.electrode_gap
    else:
        height = (grid.height + grid.dz[-1]) / config.electrode_gap
    return a*math.sqrt(max(height*height - 1., 0.))


def laplace_gradient(config, r, z):
    """単位印加電圧の解析Laplace電位の勾配 (∂φ/∂r, ∂φ/∂z) [1/m] を返す。

    Parameters
    ----------
    config : SimulationConfig
        cathode_radius・electrode_gap・deltaを使う。
    r, z : float
        評価点 [m]。外周・上端の面中心を想定する。

    Returns
    -------
    tuple of float
        半径・軸方向の勾配。外側が電極領域でも使えるよう、
        領域内側へ向かう2次精度の片側差分（刻み delta*1e-3）で求める。

    Examples
    --------
    >>> from streamer_drift_diffusion import SimulationConfig
    >>> config = SimulationConfig(delta=1e-5, electrode_gap=1e-3, cathode_radius=1e-4)
    >>> gr, gz = laplace_gradient(config, 2e-4, 1e-3)
    >>> gr < 0. < gz
    True
    """
    h = 1e-3*config.delta

    def phi(rr, zz):
        return hyperbolic_curve(1., config.cathode_radius, config.electrode_gap, rr, zz)

    def backward(f, x):
        return (3.*f(x) - 4.*f(x - h) + f(x - 2.*h))/(2.*h)

    return backward(lambda rr: phi(rr, z), r), backward(lambda zz: phi(r, zz), z)


def _spheroidal(config, r, z):
    """双曲線電極の解析解に共通な量 (q, s=a2², u=b2², S=2s+D, L_i) を返す。"""
    b = config.electrode_gap
    a2 = config.cathode_radius*b
    q2 = b*b + a2
    distance = r*r + z*z - q2
    total = 2.*q2 + distance
    root = math.sqrt(max(total*total - 4.*z*z*q2, 0.))
    u = 2.*z*z*q2/(total + root) if total + root > 0. else 0.
    spread = math.sqrt(distance*distance + 4.*r*r*q2)
    level = math.log(1./math.tan(.5*math.atan2(math.sqrt(a2), b)))
    return math.sqrt(q2), q2 - u, u, spread, level, total + root


def laplace_potential(config, r, z):
    """単位印加電圧の解析Laplace電位を、電極内部へ滑らかに延長して返す。

    hyperbolic_curve()と同じ解析式だが、電極内部で1に丸めない。
    階段状の電極セルに接する面の中心が真の電極の内側にあっても、解析電場を連続に評価できる。

    >>> from streamer_drift_diffusion import SimulationConfig
    >>> config = SimulationConfig(electrode_gap=1e-3, cathode_radius=1e-4)
    >>> round(laplace_potential(config, 0., 1e-3), 12), round(laplace_potential(config, 0., 0.), 12)
    (1.0, 0.0)
    """
    q, s, u, _, level, _ = _spheroidal(config, r, z)
    if s <= 0.:
        return math.inf
    return math.log(1./math.tan(.5*math.atan2(math.sqrt(s), math.sqrt(u)))) / level


def laplace_field_gradient(config, r, z):
    """単位印加電圧の解析Laplace電位の解析勾配 (∂φ/∂r, ∂φ/∂z) [1/m]。

    回転双曲面座標の陽な微分で、接地平面 z=0 と電極内部への延長でも有限の値を返す（z ≥ 0）。

    >>> from streamer_drift_diffusion import SimulationConfig
    >>> config = SimulationConfig(electrode_gap=1e-3, cathode_radius=1e-4)
    >>> gr, gz = laplace_field_gradient(config, 2e-4, 5e-4)
    >>> h = 1e-9
    >>> fz = (laplace_potential(config, 2e-4, 5e-4 + h) - laplace_potential(config, 2e-4, 5e-4 - h)) / (2*h)
    >>> abs(gz/fz - 1.) < 1e-6 and gr < 0.
    True
    """
    q, s, u, spread, level, twice = _spheroidal(config, r, z)
    z_over_b2 = math.sqrt(twice/(2.*q*q))
    dz = q*z_over_b2/(level*spread)
    dr = -q*r*math.sqrt(u)/(level*s*spread)
    return dr, dz


def laplace_face_field(grid, active, config):
    """各面の中心で、単位印加電圧の解析Laplace電場の法線成分 -∂φ_L/∂n [V/m] を返す。

    activeでない面と面積0の対称軸面は0。半径面の法線は+r、軸方向面は+z。
    """
    radial, axial = grid.face_ids
    field = np.zeros(grid.n_faces)
    for i in range(radial.shape[0]):
        for j in range(radial.shape[1]):
            face = radial[i, j]
            if active[face] and grid.area[face] > 0.:
                field[face] = -laplace_field_gradient(config, grid.r_faces[i], grid.zh[j])[0]
    for k in range(axial.shape[0]):
        for m in range(axial.shape[1]):
            face = axial[k, m]
            if active[face]:
                field[face] = -laplace_field_gradient(config, grid.rh[k], grid.z_faces[m])[1]
    return field



def calculate_charge_density(state, config):
    """粒子数密度から体積電荷源rho [V/m^2]を計算する。

    Parameters
    ----------
    state : SimulationState
        ne、n2p、o2p、om、o2m [m^-3]と気体マスク。
    config : SimulationConfig
        電気素量と真空の誘電率。

    Returns
    -------
    None
        state.rhoをその場で更新する。電極内は0。

    Notes
    -----
    rho = e/ε₀ * (n2p+o2p-om-o2m-ne)。半径重みは掛けない。
    円筒座標の幾何は有限体積Poisson係数側へ含める。

    Examples
    --------
    >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
    >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
    ...                           background_ionization=0., t_end=0.)
    >>> state = initialize_simulation(config)
    >>> calculate_charge_density(state, config)
    >>> float(state.rho.max())
    0.0
    """
    net = sum(charge * getattr(state, name) for name, charge in state.charges.items())
    state.rho[:] = (config.elementary_charge / config.vacuum_permittivity) * net
    state.rho[~state.gas_mask] = 0.


def calculate_electric_field(state, config, *, voltage=None):
    """全セル面の法線電場と、反応・出力用のセル中心電場を求める。

    Parameters
    ----------
    state : SimulationState
        中心電位phi [V]、気体マスク、単位境界電位。
    config : SimulationConfig
        換算に用いるガス条件。
    voltage : float, optional
        現在の印加電圧 [V]。省略時はconfig.voltage。
        インパルス計算ではcalculate_potential()が返す実際の電圧を渡す。

    Returns
    -------
    None
        er_face (nr+1,nz)、ez_face (nr,nz+1)と、
        中心ex・ey・abs_e (nr,nz) [Td]を更新する。

    Notes
    -----
    面法線電場はPoissonの有限体積係数と同じ距離・境界電位を使う。
    軸は法線電場0。電極・接地は半セル幅のDirichlet面。
    flux_neumann_boundariesでは上端と半径方向外周の法線電場も0。
    laplace_flux_boundariesでは、その法線電場を解析Laplace電場（単位応答×電圧）とする。
    analytic_laplace_fieldでは、空間電荷電位（電極・境界電圧0の解）の面電場に、
    面中心で解析微分したLaplace電場を加える。固定面での空間電荷電場は0。
    中心成分は対向する2面の算術平均で、中心abs_eはその2成分から求める。
    電極内部の面電場・中心電場は0、気体・電極間の法線電場は保持する。
    等間隔格子を対象とする。電場の単位は全てTd。

    Examples
    --------
    >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
    >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
    ...                           background_ionization=0., t_end=0.)
    >>> state = initialize_simulation(config)
    >>> calculate_charge_density(state, config)
    >>> voltage = calculate_potential(state, config, verbose=False)
    >>> calculate_electric_field(state, config, voltage=voltage)
    >>> state.er_face.shape, state.ez_face.shape
    ((3, 3), (2, 4))
    """
    voltage = config.voltage if voltage is None else voltage
    scale = molecular_density(config) * 1e-21
    grid, gas, poisson = state.grid, state.gas_mask, state.poisson
    split = poisson.analytic_laplace_field
    boundary = boundary_values(state, 0. if split else voltage)
    low_gas, high_gas = grid.adjacent(gas)
    low, high = grid.adjacent(poisson.space_charge_potential if split else state.phi)
    low, high = np.where(low_gas, low, boundary), np.where(high_gas, high, boundary)
    field = -(high-low)/(grid.distances(gas)*scale)
    field *= (low_gas | high_gas) & (grid.area > 0.) & ~poisson.insulating_faces
    fixed = poisson.flux_faces & (low_gas | high_gas)
    if split:
        # 空間電荷電位は固定面で同次Neumann。解析Laplace電場は全ての気体隣接面に加える。
        field[fixed] = 0.
        field += voltage*poisson.laplace_face_field/scale
    else:
        field[fixed] = -voltage*poisson.laplace_gradient[fixed]/scale
    er, ez = state.er_face, state.ez_face
    er[:], ez[:] = grid.split_faces(field)
    state.ex[:] = .5 * (er[:-1] + er[1:]) * gas
    state.ey[:] = .5 * (ez[:, :-1] + ez[:, 1:]) * gas
    np.hypot(state.ex, state.ey, out=state.abs_e)
