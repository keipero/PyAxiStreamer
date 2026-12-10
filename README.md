# ストリーマ放電シミュレーション

軸対称r-z有限体積モデルです。格子・演算子はNumPyと`scipy.sparse`で組み、電子移流拡散はNumbaで陽的に更新します。反応・物理係数はNumPyで評価します。
Poissonと光電離は共通の有限体積行列（`grid.conductance_matrix()`）から組み、SciPyのLU分解を再利用します。
電子密度・電位を含む全状態はNumPy配列で、`state.ne[:] = ...`のようにその場で更新します。
計算本体はFiPyに依存しません。FiPyは検証用の参照実装（`tests/fipy_reference.py`）だけで使います。
[SciPy LU再利用の仕様・検証](SCIPY_LU_REUSE.md)も参照してください。

## 実行

`pyaxistreamer-master`フォルダで、使用する仮想環境のPythonを実行してください。

```powershell
python -m pip install -r requirements.txt
python -m streamer_drift_diffusion --t-end=1e-12 --output=outputdata_smoke
```

可視化用の追加依存は`python -m pip install ".[notebook]"`、FiPy参照実装との比較テスト用の依存は`python -m pip install ".[test]"`で導入できます。
`run_streamer.ipynb`は同じ仮想環境のカーネルを使います。旧版を読み込み済みならカーネルを再起動してください。

```powershell
# 標準200×150セル、DC 4 kV、終了時刻5.001 ns
python -m streamer_drift_diffusion

# 小格子の確認計算
python -m streamer_drift_diffusion --nr=12 --nz=16 --delta=1e-4 --electrode-gap=6e-4 --t-end=3e-12 --no-output

# インパルス波形
python -m streamer_drift_diffusion --voltage-mode=impulse --impulse-peak-voltage=5000 --output=outputdata_impulse

# 適応刻み。固定／適応とも出力先はfields.zarrのないフォルダを指定する
python -m streamer_drift_diffusion --adaptive-timestep --t-end=5.001e-9 --output-interval=1e-10 --output=outputdata_adaptive

# TOMLの計算条件を読み、一部だけコマンドラインで上書きする
python -m streamer_drift_diffusion --config-file=run.toml --nr=300
```

CLIは`SimulationConfig`の全項目からtyroが生成します。項目名の`_`を`-`にしたオプションになり
（例: `dt_max`→`--dt-max`）、真偽値は`--adaptive-timestep`／`--no-adaptive-timestep`の対で指定します。
説明と既定値は`--help`で確認できます。旧オプション`--impulse-peak`・`--waveform`は
`--impulse-peak-voltage`・`--voltage-waveform-file`に変わりました。

`--config-file`には、`SimulationConfig`の項目名をキーとするTOMLを指定します。
未知のキーはエラーになり、Noneにしたい項目（`dt_max`・`chemistry_table`）はキーを省略します。
同じ項目をコマンドラインでも指定した場合は、コマンドラインの値が優先されます。

```toml
# run.toml
nr = 200
nz = 150
voltage_mode = "impulse"
impulse_peak_voltage = 5000.0
adaptive_timestep = true
t_end = 5.001e-9
output_interval = 1e-10
```

Pythonからは次のように実行できます。

```python
from streamer_drift_diffusion import SimulationConfig, run_simulation

config = SimulationConfig(adaptive_timestep=True, t_end=1e-11)
state = run_simulation(config, write_output=False, verbose=False)
```

## 数値モデル

- 電位・密度はセル中心、法線電場・電子速度は全セル面に置くスタガード配置です。
- `state.grid`がNumPyの円筒格子で、面の隣接セル、面積・体積、境界区分、距離と有限体積行列の組立を管理します。面番号はFiPyの`CylindricalGrid2D`と同じです。
- 格子は既定で幅`delta`の等間隔です。不等間隔（等比伸張）にするには次を指定します。等間隔帯は従来と同じ浮動小数点値になり、伸張部は面座標の和で領域の半径・高さが決まります（`nr*delta`とは限りません）。

| 設定 | 意味 |
|---|---|
| `grid_stretch_ratio` | 等間隔帯の外でセル幅をセルごとに掛ける比（1以上、2次精度のため1.1以下を推奨）。既定1 |
| `radial_uniform_cells` | 軸から幅`delta`にする半径方向セル数。その外側は等比で広がる。`None`は全て等間隔 |
| `axial_uniform_cells` | 幅`delta`にする軸方向セル範囲`(start, stop)`。下側（z=0向き）と上側へ等比で広がる。`None`は全て等間隔 |
| `max_cell_size` | 伸張したセル幅の上限 [m]。`None`は上限なし |

- 面とセル中心の距離・面積・体積は面座標から求め、Poisson・光電離・拡散は「面積/中心間距離」、電場は電位差/中心間距離、接線電場は半幅による線形補間で評価します。
- 密度・電位・中心電場は`(nr,nz)`、半径面は`(nr+1,nz)`、軸方向面は`(nr,nz+1)`です。
- 座標はm、密度はm⁻³、電位はV、換算電場Ex/Ey/absEはTd、速度はm/sです。
- 電極は`gas_mask=False`のセルによる階段状近似です。先端位置は`electrode_gap`、形状は`cathode_radius`で設定します。
- 軸は面積0・半径流束0。気体セル中心から電極・外端までは半セル距離を使います。
- 共通の面積・体積では2πを省略し、実粒子数・電荷の集計で一度だけ掛けます。

### Poisson求解

`rho=e/epsilon0*(n2p+o2p-om-o2m-ne)`を源として、`-laplacian(phi)=rho`から総電位を直接求めます。
気体間の面だけを`grid.conductance_matrix()`で結合し、電極・接地・外端のDirichlet条件は共有の面積・半セル距離から対角項と境界源を作ります。
金属セルは気体との結合を切った独立固定式です。大きな罰則係数は使いません。
外周・上端は双曲線電極の解析式に現在の印加電圧を掛けた電位、接地面は0 V、電極は印加電圧です。

外端の境界条件と、境界付近の人為的な放電を抑える設定：

| 設定 | 内容 |
|---|---|
| `laplace_flux_boundaries` | `"outer"` は外周、`"outer_and_top"` は上端も、法線電場を解析Laplace電場に固定する（空間電荷による電位は同次Neumann）。既定 `"none"` は解析電位のDirichlet。空間電荷が近づくと、Dirichletの外周には電場が集中する。 |
| `electrode_contact_radius` | `"outer_and_top"` で、上端のうち電極電位に固定する軸付近の半径 [m]。既定は上端の1セル上での双曲線電極の半径。 |
| `reaction_buffer_height` | 上端からこの厚さ [m] で反応・光電離・背景電離を止める。電極胴体が上端を横切る角での暴走を抑える。 |
| `analytic_laplace_field` | `true` で電場を「双曲線電極の解析Laplace電場（面中心で解析微分）＋電極電圧0で解いた空間電荷電場」に分ける（Komuroらの φ = φ_L + φ_p）。総電位を直接解くと、階段状の電極セルの角でLaplace電場が最大約2割ずれ、先端から外れた位置で早く着火する。 |
| `initial_uniform_density` | 気体全域に一様に置く準中性の初期電子密度 [m⁻³]（Komuroらは5e9）。Gaussian種に加える。 |

上端を針先端の高さに置く（`nz*delta = electrode_gap`）と電極セルはなくなり、上端の電位が電極の代わりになります。
50 kV級の過電圧では、上端で全面Dirichletにすると導体として働いて電場が集中し、全面Neumannにすると電極電位が浮くため、
先端の数mm上まで領域を取り、上端に緩衝層を置く構成が安定です。

`PoissonSolver`は初期化時に左辺行列を一度だけ組みます。
初回の求解時にSciPyの`splu()`によるSuperLU分解を作って保持し、以後は電荷と印加電圧から右辺だけを更新します。
格子・電極形状・左辺係数は固定します。これらを変更する場合は新しい`PoissonSolver`を作ってください。
LUには初期推定が不要で、微小な電荷変化を相対初期残差で省略しません。
入力・解の有限性と`max(abs(A*phi-b))/max(abs(b))`を検査し、失敗時は正本の電位を求解前へ復元して例外で停止します。
ゼロ右辺の分母には浮動小数点のtinyを使います。
通常の時間ループは成功・失敗とも終了時にLU分解を解放します。単独利用では`state.poisson.close()`を呼べます。
解放後も電位・行列を保持し、次の求解ではLU分解だけを再作成できます。

```powershell
python -m streamer_drift_diffusion --poisson-tolerance=1e-10 --t-end=0 --no-output
```

`poisson_tolerance`の既定値は1e-10です。旧SORの電位更新量の許容値とは意味が異なります。
`poisson_omega`・`poisson_progress_every`・`poisson_max_iterations`・`num_threads`と、CLIの`--poisson-omega`・`--num-threads`は廃止しました。
`p1`～`p5`・`unit_potential`・`lphi`・`pphi`、旧Poisson関数、Numba専用処理も削除しました。
この構成にPETSc・petsc4py・mpi4pyは不要です。

### 電子輸送と反応

`ElectronTransport`は同じ格子上でVan Leer（MC制限）移流と陽的拡散の面流束を計算し、セルの収支から密度を直接更新します。
Numbaカーネルは単一スレッドで動作し、初回にJITコンパイルします。MUSCLの勾配と面値の外挿は座標上の距離（流れ方向の微分、風上セル中心から面までの距離）で評価し、不等間隔・円筒格子でも幾何的に一貫します。軸方向の移流はFiPyの`VanLeerConvectionTerm`（参照実装`tests/fipy_reference.py`）と丸め誤差の範囲で一致します。半径方向はFiPyの円筒Gauss勾配（一様密度でもn/rの偽勾配が出る）と体積/面積による外挿距離を使わないため異なり、座標から直接組み立てた独立の参照実装`tests/muscl_reference.py`と一致することを確認します。
気体セル間では、電極・外端近傍の勾配を気体側の片側差分で求め、軸近傍の半径方向勾配には軸対称性を反映します。
移流の再構築面密度は旧セル密度の0～2倍に制限し、合算CFL上限にはこの流出上界を使います。
気体間のDは調和平均、電極・外部境界は気体側Dと半セル距離で吸収します。外からの流入・電子放出は含めません。
流出数は`[電極, 接地面, 上端＋外周]`の3区分です。輸送の損失項と同じ係数・旧密度から集計し、受理した更新だけ累積します。
単独で更新する場合は`transport = ElectronTransport(state, config.delta)`を一度作り、`losses = transport.step(state, dt)`を呼びます。

面分類・境界距離は輸送オブジェクトの初期化時に固定し、現在の速度・Dから作る係数は
`transport.prepare(state)`へ集約しています。Numbaでは面係数の生成とCFL集計もJITで実行します。
CFL判定、吸収損失項、3区分の流出数が同じ係数を使います。
時間ループでは`timestepping.timestep_limits(..., transport=transport)`で一度準備し、
`advance_density(..., transport=transport, prepared=True)`で再試行にも再利用します。
単独の`step()`は既定で係数を再評価します。手動で`prepared=True`を使う場合は、
速度・Dを変更するたびに`prepare()`を呼んでください。密度の変更だけなら再利用できます。
詳細と検証結果は[輸送面係数の一元化](TRANSPORT_FACE_UNIFICATION.md)を参照してください。

`electron_diffusion`は経験式と旧形式の表を使う場合の検証用一定係数[m²/s]です。
この場合の既定値0は拡散なしを表します。

反応は電子衝突電離、解離付着、三体付着、背景電離を含みます。
光電離は3項Helmholtz近似で常に計算します。乾燥空気の形式4の係数表では負イオンからの脱離も含みます。
イオンは静止近似で扱います。

## 乾燥空気の反応機構とPy3BOLOS係数表

標準の [dry_air_chemistry.yaml](streamer_drift_diffusion/data/dry_air_chemistry.yaml) は9化学種と7反応を定義します。
O₂⁻の脱離は第三体N₂・O₂の2行に展開するため、ファイルと係数表には8行あります。
N₂の15.60 eVと18.80 eVの電離は別々に評価し、どちらもN₂⁺へ加算します。
O⁻の脱離ではN₂Oを生成します。

`reactants`・`products` に化学種と整数係数、`rate` に断面積チャネル（`collision`）または脱離式（`exp_v1`）を指定します。
`photoionizing: true` はHelmholtz光電離の発光源に含める衝突電離を示します。
既存の9化学種の範囲で反応を追加・削除・並べ替えできます。生成時に元素数と電荷の保存を検査します。
別のYAMLは `--mechanism` で指定し、編集後はJSON係数表を再生成します。

Py3BOLOSで各E/Nの電子エネルギー分布（EEDF）を求め、5つの電子衝突係数と換算移動度μN・換算拡散係数DNを評価します。
密度正規化された三体付着断面積はEEDFの二体衝突計算から外し、得られたEEDFで積分してm⁶/sへ換算します。
格子では電子衝突係数を局所E/Nから補間し、脱離係数は機構の式を局所E/Nで直接評価します。

```powershell
python -m streamer_drift_diffusion.plasma_chemistry air_cross_sections.txt dry_air_v4_rates_10000td.json
python -m streamer_drift_diffusion --chemistry-table dry_air_v4_rates_10000td.json --adaptive-timestep --output outputdata_chemistry
```

Pythonからは `SimulationConfig(chemistry_table="dry_air_v4_rates_10000td.json", adaptive_timestep=True)` で指定できます。
実行Notebookでは形式4を生成して使用します。生成済みの表はNumPyで読み込めます。
過去の計算を再現するため、形式1〜3の表と、表を省略する経験式モードも利用できます。
BOLOSの輸送係数を使う形式2〜4では `electron_diffusion=0` とします。

既定の生成条件は300 K、N₂:O₂=80:20、0 Tdと0.01～10,000 Tdの正の257点、900 eV・1200セルの二次エネルギー格子です。
表の温度・組成は計算設定と一致させ、上限を超えるE/Nでは停止します。
`--min-td`、`--max-td`、`--points`、`--energy-max`、`--energy-cells` で生成条件を変更できます。
10,000 Tdでは900 eV・1200セルと1800 eV・1700セルの比較で移動度が約7%、拡散係数が約8%異なります。高電界端は暫定値です。

反応は陽的に更新し、刻みの判定には負イオンの消費も含めます。
`fields.zarr` には形式4の追加化学種N₂O（`n2o`）も保存します。
`run_config.json` には断面積・係数表・反応機構のSHA-256と生成条件を記録します。

### 二次ストリーマ用の反応機構

`streamer_drift_diffusion/data/secondary_air_chemistry.yaml` は、1.5Dモデル（1Dstreamer）の基本反応と
二次ストリーマ用の拡張（クラスターイオン N₄⁺・O₄⁺・N₂O₂⁺、O₃⁻、E/N依存の負イオン脱離、電子・イオン間の再結合）を移したものです。
電子衝突の係数はBiagiの断面積（`1Dstreamer/streamer_1d/Bolsig/Biagi_N2_O2_1026.txt`）から作ります。

```powershell
python -m streamer_drift_diffusion.plasma_chemistry ..\..\1Dstreamer\streamer_1d\Bolsig\Biagi_N2_O2_1026.txt outputdata_coefficients\secondary_air_biagi_5000td.json --mechanism streamer_drift_diffusion\data\secondary_air_chemistry.yaml --max-td 5000 --points 241
```

機構ファイルの書き方：

- `species` 節で基本9種以外の化学種を `名前: {field: 配列名, N: N原子数, O: O原子数, charge: 電荷}` と追加します。
  追加種は `state.<配列名>` で参照でき、電荷密度・時間刻みの判定・`fields.zarr` の出力に自動で入ります。
  原子と電荷が保存されない反応は読み込み時にエラーになります。
- 速度係数 `rate` は `collision`（断面積）と `exp_v1` のほかに、`constant: k`、
  `arrhenius: {A, b, Ea}`（k = A·T^b·exp(−Ea/T)、Tは気体温度）、
  `electron_temperature: {A, b}`（k = A·Te^b、Te = (2/3)⟨ε⟩/k_B をBOLOSの平均エネルギーから）、
  `field: {A, B, C, D}`（k = A·exp(−(B/(C+E/N))²)·exp(−(E/N/D)²)）を使えます。係数表の生成時にE/Nの格子上で評価します。
- 気体密度で規格化した三体付着（Biagi C47）は、第三体をO₂（`O2: 2`）とN₂（`O2: 1, N2: 1`）のどちらでも書けます。

`positive_ion_mobility`・`negative_ion_mobility` を正にすると、全ての正・負イオン種が面の電場に沿って
一次風上で移動します（拡散なし、境界では流出だけ）。イオンの陽的な上限刻みは輸送のCFL条件に含めます。

## 光電離

乾燥N₂/O₂混合気体に対して、ZheleznyakモデルをBourdonらの3項Helmholtz近似で常に評価します。
最初のLU分解は順番に行い、各更新で3項の求解を並列実行します。
`photoionization_workers`（CLIでは `--photoionization-workers`）は1～3で、既定は3です。1で逐次求解します。
気体の初期組成にはN₂とO₂の両方が必要です。背景電離は独立した設定です。

電子衝突電離の和に発光効率（範囲は (0, 1]、既定0.075）と消光補正（消光圧40 mbar）を掛けて発光源とします。
全圧は既存の気体モデルと同じ1 atmとし、酸素分圧は初期組成から固定します。
受理済みの密度から3項を解き、各反応更新でO₂を消費して電子とO₂⁺を同数生成します。
[Bourdonらの論文（式8、表2）](https://doi.org/10.1088/0963-0252/16/3/026)。
[発光効率と消光圧の設定例（Bagheriら、付録A）](https://doi.org/10.1088/1361-6595/aad768)。

境界は軸で対称、接地面と電極でゼロ、開放された外周・上端で外向きの指数減衰を仮定したRobin条件です。
原論文の3項フィットの範囲は酸素分圧と光の飛行距離の積で1〜150 Torr cmです。
境界が発光域に近い条件では、計算領域を変えて光電離源の境界依存性を確認できます。
共有格子の有限体積行列を各項について1回分解し、以後は右辺だけを更新します。
`fields.zarr` の `photoionization` に生成源 [m⁻³ s⁻¹] を電場・密度と同じ時刻で保存します。

## 時間刻みと出力時刻

電荷源 → 総電位 → 電場 → 輸送係数 → 反応係数 → 電子輸送 → 反応の順に計算します。

固定／適応とも同じ実行ループを使い、初期状態をt=0で保存します。
`t_end`まで計算し、`output_interval`ごとの出力と最終状態を保存します。全フレームで電位・電場・密度を同じ時刻に揃えます。
固定モードは`dt`を基本幅とし、出力時刻・波形の折れ点・終端に合わせる部分だけ短縮します。
実際の刻みが合算輸送CFL・反応・誘電緩和の安全上限を超える場合、または更新後の検査に失敗した場合は停止します。
適応モードは安定条件と成長率上限から刻みを選び、失敗した試行の全密度を復元してdtを半減します。
背景加算量は両モードとも`background_ionization*actual_dt/config.dt`です。
電子密度の配列はstateと輸送で共有し、棄却時は電子を含む全密度を開始時の値へ戻します。
dt_minへの無条件な切上げは行いません。イベントまでの端数は安全側の短縮なのでdt_min未満も許します。
受理した更新数が`max_steps`に達し、終了時刻へ到達していなければ失敗として停止します。

旧`max_step`・`write_every`・`adaptive_max_steps`と、CLIの`--steps`・`--write-every`・`--adaptive-max-steps`は廃止しました。
旧`max_step=N`と同じ計算時間は`t_end=(N+1)*dt`です。出力の最初のフレーム（time=0）は未更新の初期状態です。
刻みの分割や保存時刻が変わる条件では、旧計算との数値一致を自動的に保証しません。

| 設定 | 内容・既定値 |
|---|---|
| `dt` | 固定幅・背景供給の基準幅、1e-12 s |
| `dt_max` | 適応上限、省略時dt |
| `dt_min` | 必要刻みの停止下限、1e-18 s |
| `dt_safety_factor` | 共通の安全係数、0.7 |
| `dt_cfl_number` | 合算流出対角へのCFL数、0.8 |
| `dt_chemistry_fraction` | 反応割合上限、0.1 |
| `dt_growth_factor` | 刻みの増加上限倍率、1.2 |
| `max_step_retries` | 試行の縮小・再試行上限、12 |
| `max_steps` | 共通の受理step停止上限、1000000 |
| `t_end` | 共通の終了時刻[s]、5.001e-9。0なら初期状態のみ |
| `output_interval` | 共通の保存間隔[s]、1e-10 |

CLIの全項目と既定値は`python -m streamer_drift_diffusion --help`で確認できます。

## 保存形式と可視化

出力はxarrayで扱えるZarr形式です。出力フォルダには次のファイルを作ります。

| ファイル | 内容 |
|---|---|
| `fields.zarr` | 次元`(time, r, z)`の場。全化学種の密度`ne`・`n2`・`o2`・`n2p`・`o2p`・`om`・`o2m`・`o`・`n2o`[m⁻³]、総電位`phi`[V]、中心の換算電場`ex`・`ey`・`abs_e`[Td]、光電離源`photoionization`[m⁻³ s⁻¹]。座標は`time`[s]・`r`・`z`（セル中心[m]）と`step`・`dt`。静的な`gas_mask`・`volume`（2πを省略）も含む |
| `history.zarr` | 次元`(step,)`の受理更新ごとの刻み・各制約・支配条件`limiting`・再試行数・電子数・電荷・流出収支 |
| `run_config.json` | 設定・ライブラリ版・数値手法の説明。`fields.zarr`の属性`run_config`にも同じ内容を保存 |
| `failure.zarr` | 停止時だけ作る診断。状態の全数値配列（中心は`(r, z)`、面は`(r_face, z)`・`(r, z_face)`）と、属性`step`・`time`・`error` |

`fields.zarr`は出力時刻ごとにtime方向へ追記するので、計算が途中で止まってもそれまでのフレームを読めます。
出力先に`fields.zarr`がすでにあれば、計算条件の混在を防ぐため停止します。

```python
from streamer_drift_diffusion.output import open_fields, open_history

fields = open_fields("outputdata_adaptive")   # xarray.Dataset（遅延読込み）
fields.ne.sel(time=1e-9, method="nearest").plot(x="r", y="z")
fields.abs_e.isel(r=0).plot(x="time", y="z")   # 軸上のストリーク図
history = open_history("outputdata_adaptive")
history.dt.plot()
```

保存済み結果は`notebooks/`の描画Notebook、`notebooks/animate_abs_ez.py`で参照できます。
`notebooks/plot_axial_field_profiles.ipynb` は同じ時刻と半径の電場・化学種密度を並べて表示します。
CSV出力（`ne*.csv`・`times.csv`など）は廃止しました。旧形式の保存済みフォルダは描画Notebookでは読めないため、必要なら計算を再実行してください。
`tests/validate_c_*.py`・`tests/report_c_validation.py`は、旧CSV出力とC版を比べた履歴用の道具としてそのまま残しています。

## C++ 計算核（native_core）

設定に`native_core = true`を加えると、1ステップの計算（電荷・Poisson・電場・移動度と拡散係数・反応係数・光電離・
時間刻みの上限・輸送・反応・刻みの再試行）をすべてC++で行います。状態の配列はC++側に置き、Pythonは時刻・電圧波形・
出力だけを受け持ちます。配列をPythonの状態へ戻すのは出力時刻・停止時・終了時だけです。
表形式（schema 4）の反応機構にだけ対応し、それ以外の設定ではエラーになります。

Poissonと光電離のHelmholtz方程式は、LUの代わりにマルチグリッド前処理付きCGで解きます
（単精度Vサイクル、z・r方向の線緩和、粗格子は再離散化）。Poissonの初期値は直近3回の解の時間外挿です。
打切りは`poisson_tolerance`（残差の最大値が右辺の最大値に対してこの比以下）に従います。

ビルドにはCMakeとVisual Studio 2022が必要です。

```powershell
powershell -ExecutionPolicy Bypass -File cpp/build.ps1
```

`streamer_drift_diffusion/_native/streamer_native.dll`ができていなければ、`tests/test_native*.py`はスキップされます。
Bagheri 2018 ケース1（5 µm、284×2500セル）の0〜16 nsは、Python版の約12時間に対して76分（1ステップ約0.18 s、8スレッド）で、
ステップ数・dt・先端位置・最大電場・全電荷がPython版と一致しました（電子密度の差は16 nsで相対1.7e-6）。

## 半陰的電場（semi_implicit_field）

設定に`semi_implicit_field = true`を加えると、電場を半陰的に解き、誘電緩和時間による刻みの制限を外します。
次の刻みで流れる電流による電荷の変化を電場に先取りし、

  -∇·[(1 + Δt σ/ε₀)∇φ] = ρ/ε₀、σ = e(μₑnₑ + Σ|q|μᵢnᵢ)

を解きます。σは面の値（移動度は前の刻みの値、密度は両隣の大きい方）です。`analytic_laplace_field`では、解析Laplace電場が運ぶ
電流の分 -V∇·(Δt σ/ε₀ E_L) を右辺に加えます。Δtは「次の刻みで使い得る最大の幅」（前の刻み×`dt_growth_factor`と前の刻みの
物理上限の小さい方）で、実際の刻みはこれを超えないように切り詰めます（履歴の`limiting`が`implicit`）。
誘電緩和の上限は履歴`dt_dielectric`に記録するだけで、刻みの選択には使いません。
Python版（毎刻みLU分解）とC++計算核（毎刻みマルチグリッド階層を作り直す）の両方に対応し、両者の結果は一致します。

Komuro 50 kVケース（`benchmarks/komuro/a7e_stretched25.toml`、7.4万セル、C++計算核、8スレッド）の0〜4 nsでは、
ステップ数が53704から5804、計算時間が2時間23分から18分になりました（dt_max = 1e-12 s。2 ns以降はdt_maxで決まり、
誘電緩和の上限の約20倍）。陽的な計算との差は、先端位置で1.5%以内、先端電場で3%以内です。
dt_maxを2.5e-13 sにすると差はおよそ半分になり、2e-12 sにしても1e-12 sとほぼ同じ結果（4908ステップ）でした。

## コード構成

| ファイル | 役割 |
|---|---|
| `grid.py` | 共有格子・幾何・隣接関係・境界区分・有限体積行列 |
| `simulation_types.py` | 計算設定と状態 |
| `initial_conditions.py` | 設定検査、初期密度とソルバーの生成 |
| `electrostatics.py` | Poisson、電荷源、換算電場、境界電位 |
| `transport.py`、`_transport_kernel.py` | 共通の面係数・輸送CFL、電子輸送と吸収・流出数 |
| `transport_coefficients.py` | 面の移動度・速度、中心のD |
| `reactions.py` | 反応係数と密度更新 |
| `kinetics.py` | Cantera機構の化学量論と格子上の質量作用則 |
| `timestepping.py` | 安定刻み、共通のadvance_density()、試行の受理・復元 |
| `simulation.py` | 固定／適応の共通時間ループと同時刻の電場・係数準備 |
| `voltage_waveforms.py` | DC・インパルス入力、補間・単位換算 |
| `output.py` | xarray・Zarrの場・刻み履歴・停止診断とその読込み |
| `__main__.py` | tyroによるCLIとTOML設定の読込み |
| `native.py`、`native_engine.py` | C++計算核の読込み（輸送核・マルチグリッド）と、1ステップを丸ごと受け持つエンジンの外殻 |
| `cpp/src/` | C++計算核（`engine.cpp`・`multigrid.cpp`・`transport.cpp`） |

## 検証

計算本体の関数・クラスにはNumPy形式のdocstringを付けます。
引数・戻り値・例外に加え、物理量の単位、配列形状、状態を更新する範囲を説明し、
可能な限り小格子や一時フォルダで実行できる`Examples`を添えます。
docstringはコード削減の対象にせず、削減量は説明を除く実装行数で評価します。
SciPy LU再利用後もNumPy形式のdocstringと`Examples`を維持しています。
BOLOS輸送の追加後、全モジュールのdoctest計334項目と回帰テスト120件が成功しました。
廃止した関数の物理条件は共通処理の説明へ引き継いでいます。

例えば時間ループの`Examples`は次のコマンドで実行できます。

```powershell
python -c "import doctest; import streamer_drift_diffusion.simulation as m; doctest.testmod(m, raise_on_error=True)"
```

数値モデルと入出力の回帰テストは次で実行します。

```powershell
python -m unittest discover -s tests
```

`tests/poisson_reference.py`の独立した小格子直接解と比較し、`tests/fipy_reference.py`でFiPyの格子・Poisson行列・Van Leer輸送とも一致を確認します。
既知の放物線解、正負電圧、離散Gauss則、微小電荷変化、非有限入力・残差異常、
輸送の粒子収支、Gaussian格子収束、時間精度、試行の復元、Zarr出力・CLI・波形も検証対象です。
RB-SORの更新順やスレッド数に固有のテストは、新しいPoissonの物理・数値検証へ置き換えています。

- [時間ループ・出力統合の仕様と検証](TIME_LOOP_UNIFICATION.md)
- [輸送面係数の一元化](TRANSPORT_FACE_UNIFICATION.md)
- [FiPy変数を正本とする状態管理（廃止。NumPy配列へ移行済み）](FIPY_STATE_UNIFICATION.md)
- [Poisson移行の結果・精度・性能](FIPY_POISSON_MIGRATION.md)
- [FiPy輸送移行と格子共通化の履歴](FIPY_MIGRATION_PLAN.md)
- [コード削減の設計案](CODE_REDUCTION_PROPOSAL.md)
- [初期のJulia・C比較の履歴](VALIDATION.md)

Julia・C比較スクリプトは旧モデルと外部実行環境を前提とする履歴検証用です。
現在のPoisson移行の確認は、独立直接解と物理条件を揃えた移行比較を基準にしてください。
数値互換性の確認は、長時間のストリーマ発展や物理モデルの妥当性の保証とは別です。
