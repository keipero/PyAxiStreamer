"""共有の円筒格子、全面の隣接関係・幾何係数・境界分類と有限体積行列。"""
import math
import numpy as np
from scipy.sparse import coo_matrix


def _axis_coordinates(count, delta, uniform, ratio, cap):
    """1方向の面座標・セル中心・セル幅を返す。

    uniform=(start, stop)のセルは幅delta。start未満は下向き、stop以降は上向きに
    セルごとにratio倍（cap以下）で広げる。等間隔部分は面i*delta・中心(i+.5)*deltaを
    そのまま使い、従来の等間隔格子と同じ浮動小数点値にする。
    """
    start, stop = uniform
    widths = np.full(count, float(delta))
    for k in range(start - 1, -1, -1):
        widths[k] = widths[k + 1]*ratio
    for k in range(stop, count):
        widths[k] = widths[k - 1]*ratio
    if cap is not None:
        np.minimum(widths, cap, out=widths)
    faces = np.concatenate(([0.], np.cumsum(widths)))
    centers = .5*(faces[:-1] + faces[1:])
    band = np.arange(start, stop)
    origin = faces[start] if start else 0.
    faces[start:stop + 1] = origin + np.arange(stop - start + 1)*delta
    centers[band] = origin + (band - start + .5)*delta
    if stop < count:
        faces[stop + 1:] = faces[stop] + np.cumsum(widths[stop:])
        centers[stop:] = .5*(faces[stop:-1] + faces[stop + 1:])
    return faces, centers, widths


def load_grid_faces(path):
    """grid_faces_fileから半径・軸方向の面座標 (r_faces, z_faces) [m] を読む。"""
    with np.load(path) as data:
        return np.asarray(data["r_faces"], float), np.asarray(data["z_faces"], float)


def face_coordinates(config):
    """設定から半径・軸方向の(面座標, セル中心, セル幅)を返す。

    Parameters
    ----------
    config : SimulationConfig
        nr・nz・delta・grid_stretch_ratio・radial_uniform_cells・
        axial_uniform_cells・max_cell_sizeを使う。

    Returns
    -------
    tuple
        ((r_faces, rh, dr), (z_faces, zh, dz))。面座標は長さn+1で0から始まる [m]。

    Notes
    -----
    grid_faces_fileを指定した場合はその面座標をそのまま使う。
    radial_uniform_cellsがNoneなら半径方向は全て等間隔。整数nなら軸から
    n個のセルが幅deltaで、その外側はセルごとにgrid_stretch_ratio倍に広がる。
    axial_uniform_cellsは(start, stop)で、その範囲のセルが幅delta、
    下側（z=0向き）と上側へそれぞれ等比で広がる。Noneなら全て等間隔。

    Examples
    --------
    >>> from streamer_drift_diffusion import SimulationConfig
    >>> config = SimulationConfig(nr=4, nz=3, delta=1., grid_stretch_ratio=2.,
    ...                           radial_uniform_cells=2)
    >>> (r_faces, rh, dr), (z_faces, zh, dz) = face_coordinates(config)
    >>> r_faces.tolist(), dr.tolist(), z_faces.tolist()
    ([0.0, 1.0, 2.0, 4.0, 8.0], [1.0, 1.0, 2.0, 4.0], [0.0, 1.0, 2.0, 3.0])
    """
    if config.grid_faces_file is not None:
        return tuple((faces, .5*(faces[:-1] + faces[1:]), np.diff(faces))
                     for faces in load_grid_faces(config.grid_faces_file))
    ratio, cap = config.grid_stretch_ratio, config.max_cell_size
    radial = config.radial_uniform_cells
    axial = config.axial_uniform_cells
    radial = (0, config.nr) if radial is None else (0, int(radial))
    axial = (0, config.nz) if axial is None else tuple(int(k) for k in axial)
    return (_axis_coordinates(config.nr, config.delta, radial, ratio, cap),
            _axis_coordinates(config.nz, config.delta, axial, ratio, cap))


class CylindricalGrid:
    """軸対称r-zの構造格子（等間隔または等比伸張）と、全処理で共有する面情報を生成する。

    Parameters
    ----------
    config : SimulationConfig
        格子寸法・物理定数・境界・刻み制御を保持する設定。変更しない。

    Attributes
    ----------
    shape : tuple of int
        セル配列形状(nr,nz)。
    n_cells, n_faces : int
        セル数と全面数。
    spacing : float
        最小（等間隔部分）のセル幅delta [m]。
    uniform : bool
        全セルが幅spacingの等間隔格子か。
    r_faces, z_faces : ndarray
        各方向の面座標（長さnr+1, nz+1）[m]。
    dr, dz : ndarray
        各方向のセル幅 [m]。
    radius, height : float
        領域の半径・高さ（最後の面座標）[m]。
    half_low, half_high : ndarray, shape (nfaces,)
        面から低い・高い座標側のセル中心までの距離 [m]。領域外の側は存在する側の値。
    volume : ndarray, shape (nr, nz)
        2πを省略したセル体積 [m³]。
    area : ndarray, shape (nfaces,)
        2πを省略した全面積 [m²]。対称軸は0。
    areas : tuple of ndarray
        全半径面(nr+1,nz)と全軸方向面(nr,nz+1)の面積。
    low, high : ndarray of int, shape (nfaces,)
        各面の座標が小さい側・大きい側のセル番号。領域外は-1。
    valid_low, valid_high : ndarray of bool, shape (nfaces,)
        対応する隣接セルが領域内に存在するか。
    directions : ndarray, shape (2, nfaces)
        面が属する座標方向の単位ベクトル。符号は常に座標増加方向。
    face_ids : tuple of ndarray of int
        半径・軸方向の全面配列から面番号への対応表。
    boundary_kind : ndarray of int, shape (nfaces,)
        内部面0、接地面1、その他外部面2。実際の吸収面は気体マスクで別途判定する。
        接地面は下端 z = 0 の平板（electrode_shape="coaxial" では外周の円筒）。
    mirror_faces : ndarray of bool, shape (nfaces,)
        鏡映の境界面（電位・粒子・光電離とも法線方向の流れ0）。"coaxial" の下端と上端だけTrue。
    r, z : ndarray
        各方向のセル下側境界 [m]。最終境界を含めない。
    rh, zh : ndarray
        各方向のセル中心 [m]。

    Notes
    -----
    セル配列は(nr,nz)で、セル番号i+nr*jはFortran順に対応する。
    面番号はFiPyのGrid2Dと同じで、軸方向面i+nr*jの後に半径面i+(nr+1)*jが続く。
    面値の正方向は座標増加方向。low/highがその両側セルで、領域外は-1。
    面積・体積は共通係数2πを省略し、粒子数・電荷の集計時に一度だけ掛ける。
    格子形状は計算中に変更しない。気体・電極の区別は各操作のgas引数で与える。

    Examples
    --------
    >>> from streamer_drift_diffusion import SimulationConfig
    >>> grid = CylindricalGrid(SimulationConfig(nr=2, nz=3))
    >>> grid.volume.shape
    (2, 3)
    >>> [area.shape for area in grid.areas]
    [(3, 3), (2, 4)]
    """
    def __init__(self, config):
        """設定から共有メッシュと面の隣接・方向・幾何情報を初期化する。

        Parameters
        ----------
        config : SimulationConfig
            格子寸法・物理定数・境界・刻み制御を保持する設定。変更しない。

        Notes
        -----
        configはvalidate_config()による検査後に渡す。属性の単位・形状はクラスの説明を参照。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig
        >>> grid = CylindricalGrid(SimulationConfig(nr=2, nz=3))
        >>> grid.shape
        (2, 3)
        """
        nr, nz, d = config.nr, config.nz, config.delta
        self.shape, self.spacing = (nr, nz), d
        self.n_cells, n_axial = nr*nz, nr*(nz+1)
        self.n_faces = n_axial + (nr+1)*nz
        (self.r_faces, self.rh, self.dr), (self.z_faces, self.zh, self.dz) = face_coordinates(config)
        self.r, self.z = self.r_faces[:-1], self.z_faces[:-1]
        self.radius, self.height = float(self.r_faces[-1]), float(self.z_faces[-1])
        self.uniform = bool(np.all(self.dr == d) and np.all(self.dz == d))
        self.volume = self.rh[:, None]*(self.dr[:, None]*self.dz[None, :])
        i, j = np.arange(nr+1)[:, None], np.arange(nz)[None, :]
        radial = n_axial + i + (nr+1)*j
        k, m = np.arange(nr)[:, None], np.arange(nz+1)[None, :]
        axial = k + nr*m
        self.face_ids = (radial, axial)
        cell = lambda a, b, inside: np.where(inside, a + nr*b, -1)
        self.low = np.empty(self.n_faces, dtype=int)
        self.high = np.empty(self.n_faces, dtype=int)
        self.low[radial], self.high[radial] = cell(i-1, j, i > 0), cell(i, j, i < nr)
        self.low[axial], self.high[axial] = cell(k, m-1, m > 0), cell(k, m, m < nz)
        self.valid_low, self.valid_high = self.low >= 0, self.high >= 0
        self.directions = np.zeros((2, self.n_faces))
        self.directions[0, radial], self.directions[1, axial] = 1., 1.
        self.area = np.empty(self.n_faces)
        self.area[radial] = self.r_faces[:, None]*self.dz[None, :]
        self.area[axial] = np.broadcast_to((self.rh*self.dr)[:, None], axial.shape)
        # 面の両側セルの中心から面までの距離。領域外の側には存在する側の値を補う。
        self.half_low, self.half_high = np.empty(self.n_faces), np.empty(self.n_faces)
        for ids, width, count in ((radial, self.dr, nr), (axial, self.dz, nz)):
            index = np.arange(count + 1)
            lower = .5*width[np.clip(index - 1, 0, count - 1)]
            upper = .5*width[np.clip(index, 0, count - 1)]
            shape = (-1, 1) if ids is radial else (1, -1)
            self.half_low[ids] = np.broadcast_to(lower.reshape(shape), ids.shape)
            self.half_high[ids] = np.broadcast_to(upper.reshape(shape), ids.shape)
        exterior = ~(self.valid_low & self.valid_high)
        self.boundary_kind = np.where(exterior, 2, 0)
        self.mirror_faces = np.zeros(self.n_faces, dtype=bool)
        if getattr(config, "electrode_shape", "hyperboloid") == "coaxial":
            self.boundary_kind[radial[-1]] = 1
            self.mirror_faces[axial[:, 0]] = self.mirror_faces[axial[:, -1]] = True
        else:
            self.boundary_kind[axial[:, 0]] = 1
        self.areas = self.split_faces(self.area)

    def pack_faces(self, radial, axial):
        """半径・軸方向の全面配列を、共有メッシュの面番号順へ変換する。

        Parameters
        ----------
        radial : ndarray, shape (nr+1, nz)
            座標増加方向を正とする半径面の値。
        axial : ndarray, shape (nr, nz+1)
            同じ単位・意味を持つ軸方向面の値。

        Returns
        -------
        ndarray, shape (nfaces,)
            面番号順の新しい配列。dtypeは両入力から決める。

        Raises
        ------
        ValueError
            片方の面配列の形状が共有格子に一致しない。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
        >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
        ...                           background_ionization=0., t_end=0.)
        >>> state = initialize_simulation(config)
        >>> grid = state.grid
        >>> import numpy as np
        >>> values = grid.pack_faces(np.zeros((3, 3)), np.ones((2, 4)))
        >>> values.shape
        (17,)
        """
        if radial.shape != self.face_ids[0].shape or axial.shape != self.face_ids[1].shape:
            raise ValueError("velocities must have radial (nr+1,nz) and axial (nr,nz+1) face shapes")
        result = np.empty(self.n_faces, dtype=np.result_type(radial, axial))
        result[self.face_ids[0]], result[self.face_ids[1]] = radial, axial
        return result

    def split_faces(self, values):
        """共有メッシュ順の値を、全半径面・全軸方向面へ分ける。

        Parameters
        ----------
        values : array_like, shape (nfaces,)
            面番号順の値。単位は呼出側の量に従う。

        Returns
        -------
        tuple of ndarray
            形状(nr+1,nz)と(nr,nz+1)の配列。入力値のコピー。

        Notes
        -----
        pack_faces()と逆の対応を使う。境界面を省略しない。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
        >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
        ...                           background_ionization=0., t_end=0.)
        >>> state = initialize_simulation(config)
        >>> grid = state.grid
        >>> import numpy as np
        >>> radial, axial = grid.split_faces(np.arange(grid.n_faces))
        >>> radial.shape, axial.shape
        ((3, 3), (2, 4))
        """
        return tuple(np.asarray(values)[ids] for ids in self.face_ids)

    def adjacent(self, values):
        """各面の両側のセル値を取得し、領域外には0を与える。

        Parameters
        ----------
        values : ndarray, shape (nr, nz)
            セル中心値。bool配列の場合、領域外はFalse。

        Returns
        -------
        tuple of ndarray
            各々形状(nfaces,)の配列。入力のdtypeと単位を保持する。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
        >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
        ...                           background_ionization=0., t_end=0.)
        >>> state = initialize_simulation(config)
        >>> grid = state.grid
        >>> import numpy as np
        >>> low, high = grid.adjacent(np.ones(grid.shape))
        >>> low.shape == high.shape
        True
        """
        padded = np.append(values.ravel(order='F'), np.zeros(1, dtype=values.dtype))
        return padded[self.low], padded[self.high]

    def interior(self, gas):
        """両側が気体セルである内部面を判定する。

        Parameters
        ----------
        gas : ndarray of bool, shape (nr, nz)
            気体True、電極Falseのマスク。

        Returns
        -------
        ndarray of bool, shape (nfaces,)
            気体－気体面だけがTrue。外部境界・電極面はFalse。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
        >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
        ...                           background_ionization=0., t_end=0.)
        >>> state = initialize_simulation(config)
        >>> grid = state.grid
        >>> bool(grid.interior(state.gas_mask).any())
        True
        """
        low, high = self.adjacent(gas)
        return low & high

    def distances(self, gas):
        """面の両側が気体かどうかに応じて離散化距離を返す。

        Parameters
        ----------
        gas : ndarray of bool, shape (nr, nz)
            気体・電極マスク。

        Returns
        -------
        ndarray, shape (nfaces,)
            気体間は両セル中心の間隔、それ以外は気体側セルの半幅 [m]。
            等間隔格子ではspacingとspacing/2。

        Notes
        -----
        気体－電極・外部境界では、気体中心から境界面までの半セル距離になる。
        金属間や対称軸にも補助値（高い座標側の半幅）を返すが、物理流束はマスク・面積0で無効にする。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
        >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
        ...                           background_ionization=0., t_end=0.)
        >>> state = initialize_simulation(config)
        >>> grid = state.grid
        >>> import numpy as np
        >>> distances = grid.distances(state.gas_mask)
        >>> bool(np.allclose(distances[grid.interior(state.gas_mask)], config.delta))
        True
        """
        low, high = self.adjacent(gas)
        return np.where(low & high, self.half_low + self.half_high,
                        np.where(low, self.half_low, self.half_high))


    def sum_faces(self, low_values, high_values=None):
        """面の寄与を、隣接する両側のセルへ集計する。

        Parameters
        ----------
        low_values : ndarray, shape (nfaces,)
            面の座標が小さい側のセルへ加える値。
        high_values : ndarray, shape (nfaces,), optional
            大きい側へ加える値。Noneならlow_valuesと同じ値を加える。

        Returns
        -------
        ndarray, shape (nr, nz)
            集計後のセル値。単位は入力と同じ。

        Notes
        -----
        領域外セルへの寄与は無視する。気体マスクによる除外や、面積の乗算は行わない。
        保存則の発散評価では両側に逆符号を、損失対角では同符号の寄与を渡す。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig, initialize_simulation
        >>> config = SimulationConfig(nr=2, nz=3, voltage=0., nmax=0.,
        ...                           background_ionization=0., t_end=0.)
        >>> state = initialize_simulation(config)
        >>> grid = state.grid
        >>> import numpy as np
        >>> float(grid.sum_faces(np.ones(grid.n_faces)).max())
        4.0
        """
        high_values = low_values if high_values is None else high_values
        low = np.bincount(self.low[self.valid_low], weights=low_values[self.valid_low], minlength=self.n_cells)
        high = np.bincount(self.high[self.valid_high], weights=high_values[self.valid_high], minlength=self.n_cells)
        return (low+high).reshape(self.shape, order='F')

    def conductance_matrix(self, conductance, diagonal, cells=None):
        """面コンダクタンスとセル対角から、対称な有限体積行列を組む。

        Parameters
        ----------
        conductance : ndarray, shape (nfaces,)
            内部面の結合係数（例: 面積/距離）。0の面と外部面は結合しない。
        diagonal : ndarray, shape (ncells,)
            対象セルの対角への追加値。cells指定時はその対象セルだけの長さ。
            Dirichlet境界・吸収・体積項など、面結合以外の寄与を与える。
        cells : ndarray of bool, shape (nr, nz), optional
            未知数にするセル。Noneなら全セル。行列の行はFortran順に詰める。

        Returns
        -------
        scipy.sparse.csc_matrix
            対角に結合係数の和とdiagonal、非対角に-conductanceを持つ行列。
            -∇·(c∇u)の体積積分形で、splu()へそのまま渡せる。

        Raises
        ------
        ValueError
            結合する面が対象外のセルに接する、またはdiagonalの長さが不正。

        Notes
        -----
        2πは省略した面積・体積の規約に従う。Dirichlet面の寄与は呼出側がdiagonalと右辺へ入れる。

        Examples
        --------
        >>> from streamer_drift_diffusion import SimulationConfig
        >>> import numpy as np
        >>> grid = CylindricalGrid(SimulationConfig(nr=2, nz=1))
        >>> conductance = np.where(grid.valid_low & grid.valid_high, 1., 0.)
        >>> grid.conductance_matrix(conductance, np.zeros(2)).toarray().tolist()
        [[1.0, -1.0], [-1.0, 1.0]]
        """
        flat = np.ones(self.n_cells, dtype=bool) if cells is None else np.asarray(cells).ravel(order='F')
        index = np.full(self.n_cells, -1)
        index[flat] = np.arange(np.count_nonzero(flat))
        size = np.count_nonzero(flat)
        if np.shape(diagonal) != (size,):
            raise ValueError("diagonal must have one value per unknown cell")
        faces = np.flatnonzero(self.valid_low & self.valid_high & (conductance != 0.))
        left, right = index[self.low[faces]], index[self.high[faces]]
        if np.any(left < 0) or np.any(right < 0):
            raise ValueError("coupled faces must connect unknown cells")
        values, cell = conductance[faces], np.arange(size)
        return coo_matrix(
            (np.r_[-values, -values, values, values, diagonal],
             (np.r_[left, right, left, right, cell], np.r_[right, left, left, right, cell])),
            shape=(size, size)).tocsc()


def _rod_parts(config):
    """rod の (先端の高さ b, 本体の半径 R, 本体の半球の中心, 突起の半径 p, 突起の半球の中心) を返す。"""
    b, radius = config.electrode_gap, config.cathode_radius
    protrusion = getattr(config, "rod_protrusion_radius", 0.)
    length = getattr(config, "rod_protrusion_length", 0.) if protrusion > 0 else 0.
    return b, radius, b + length + radius, protrusion, b + protrusion


def electrode_metal(config, r, z):
    """点 (r, z) [m] が電極の内部（表面を含む）なら True を返す（配列はブロードキャスト）。

    "hyperboloid" は (z/b)² - r²/(R b) >= 1、"rod" は先端の半球の中心
    z_c = b + R から半径 R の球の内部か、z >= z_c かつ r <= R の円柱（R = cathode_radius、
    b = electrode_gap）。突起（rod_protrusion_radius = p > 0）があれば本体は
    rod_protrusion_length = L だけ上がり（z_c = b + L + R）、中心 b + p の半径 p の球と、
    その上の r <= p の円柱を加える。"coaxial" は全ての高さで r <= R の線。

    >>> from streamer_drift_diffusion import SimulationConfig
    >>> rod = SimulationConfig(electrode_shape="rod", electrode_gap=1e-3, cathode_radius=1e-4)
    >>> electrode_metal(rod, np.array([0., 0., 1e-4, 1.01e-4]), np.array([.99e-3, 1.001e-3, 1.1e-3, 5e-3])).tolist()
    [False, True, True, False]
    >>> bump = SimulationConfig(electrode_shape="rod", electrode_gap=1e-3, cathode_radius=1e-4,
    ...                         rod_protrusion_radius=2e-5, rod_protrusion_length=1e-4)
    >>> electrode_metal(bump, np.array([0., 0., 3e-5, 3e-5]), np.array([.99e-3, 1.001e-3, 1.05e-3, 1.25e-3])).tolist()
    [False, True, False, True]
    """
    b, radius = config.electrode_gap, config.cathode_radius
    r, z = np.asarray(r, dtype=float), np.asarray(z, dtype=float)
    shape = getattr(config, "electrode_shape", "hyperboloid")
    if shape == "coaxial":
        return (r <= radius) & (z == z)
    if shape == "rod":
        b, radius, center, protrusion, tip = _rod_parts(config)
        metal = (r*r + (z - center)**2 <= radius*radius) | ((z >= center) & (r <= radius))
        if protrusion > 0:
            metal |= (r*r + (z - tip)**2 <= protrusion*protrusion) | ((z >= tip) & (r <= protrusion))
        return metal
    return (z/b)**2 - r*r/(radius*b) >= 1.


def _cap_radius(z, center, radius):
    """中心 center・半径 radius の半球＋円柱の、高さ z での表面の半径（表面がなければ 0）。"""
    if z >= center:
        return radius
    return math.sqrt(max(radius*radius - (z - center)**2, 0.))


def _cap_height(r, center, radius):
    """中心 center・半径 radius の半球＋円柱の、半径 r での表面の下端の高さ（r > radius なら inf）。"""
    if r > radius:
        return math.inf
    return center - math.sqrt(radius*radius - r*r)


def electrode_surface_radius(config, z):
    """高さ z [m] での電極表面の半径 [m]（表面がその高さになければ 0）。"""
    b, radius = config.electrode_gap, config.cathode_radius
    if getattr(config, "electrode_shape", "hyperboloid") == "coaxial":
        return radius
    if getattr(config, "electrode_shape", "hyperboloid") == "rod":
        b, radius, center, protrusion, tip = _rod_parts(config)
        surface = _cap_radius(z, center, radius)
        # 本体と突起はどちらも軸から表面までが金属なので、和集合の表面は大きい方の半径。
        return max(surface, _cap_radius(z, tip, protrusion)) if protrusion > 0 else surface
    return math.sqrt(max(radius*b*((z/b)**2 - 1.), 0.))


def electrode_surface_height(config, r):
    """半径 r [m] での電極表面の下端の高さ [m]（rod・coaxial で r > 半径なら inf）。"""
    b, radius = config.electrode_gap, config.cathode_radius
    if getattr(config, "electrode_shape", "hyperboloid") == "coaxial":
        return math.inf if r > radius else -math.inf
    if getattr(config, "electrode_shape", "hyperboloid") == "rod":
        b, radius, center, protrusion, tip = _rod_parts(config)
        surface = _cap_height(r, center, radius)
        # どちらも下端から上は全て金属なので、和集合の下端は低い方。
        return min(surface, _cap_height(r, tip, protrusion)) if protrusion > 0 else surface
    return b*math.sqrt(1. + r*r/(radius*b))


def initialize_grid(config):
    """共有格子と、既存の計算・出力が参照する幾何配列を返す。

    Parameters
    ----------
    config : SimulationConfig
        格子寸法・物理定数・境界・刻み制御を保持する設定。変更しない。

    Returns
    -------
    dict
        grid、r/z、rh/zh、dr/dz、volume、sr/sz、gas_mask、electron_lossesを含む。
        中心配列は(nr,nz)、座標は各方向の1次元。electron_lossesは長さ3。

    Notes
    -----
    幾何量はCylindricalGridから取得し、volume/sr/szはその配列への参照・ビュー。
    気体マスクは電極（electrode_shape）の階段近似で、累積流出数は0から始める。
    configの検査は呼出側のvalidate_config()が担当する。

    Examples
    --------
    >>> from streamer_drift_diffusion import SimulationConfig
    >>> arrays = initialize_grid(SimulationConfig(nr=2, nz=3))
    >>> arrays['volume'] is arrays['grid'].volume
    True
    >>> arrays['electron_losses'].tolist()
    [0.0, 0.0, 0.0]
    """
    grid = CylindricalGrid(config)
    gas = ~electrode_metal(config, grid.rh[:, None], grid.zh[None, :])
    return dict(grid=grid, r=grid.r, z=grid.z, rh=grid.rh, zh=grid.zh,
                dr=grid.dr, dz=grid.dz,
                volume=grid.volume, sr=grid.areas[0][:-1], sz=grid.areas[1][:, :-1],
                gas_mask=gas, electron_losses=np.zeros(3))
