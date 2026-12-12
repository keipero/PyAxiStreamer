// 1 ステップ分のセル計算をまとめて受け持つ C++ エンジン。
//
// Python 版（simulation.prepare_step・timestepping.timestep_limits / advance_density）と同じ処理を、
// 状態配列を C++ 側に保持したまま行う。Python は時刻の管理・出力だけを担い、
// 1 ステップに prepare（電場・係数・光電離・時間刻みの上限）と advance（輸送・反応・再試行）を
// 1 回ずつ呼ぶ。配列は出力時刻にだけ受け渡す。
//
// 配列の並び: セルは Fortran 順（c = i + nr*j）、面は grid.py の面番号
// （軸方向面 k + nr*m が先、半径面 n_axial + i + (nr+1)*j が後）。
// 対応する化学機構は表形式（schema 4）の質量作用則だけ。
// 演算の順序は Python 版（NumPy）に揃えてあり、反復解法以外の部分は丸めまで一致する。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"
#include "multigrid.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

SN_API int sn_transport_prepare(
    index_t nr, index_t nz, index_t n_faces,
    const double* speed, const double* coefficient, const std::uint8_t* gas,
    const index_t* radial, const index_t* axial, const index_t* low, const index_t* high,
    const std::uint8_t* low_gas, const std::uint8_t* high_gas, const std::uint8_t* interior,
    const double* area, const double* volume, const double* distance, const double* gain,
    double* advection, double* diffusion, double* absorption,
    double* transport_max_out, double* diffusion_max_out);

SN_API int sn_transport_update(
    index_t nr, index_t nz, index_t n_faces, index_t n_axial,
    const double* old, const std::uint8_t* gas, const std::uint8_t* centered,
    const index_t* radial, const index_t* axial, const index_t* low, const index_t* high,
    const std::uint8_t* low_gas, const std::uint8_t* interior,
    const double* area, const double* volume,
    const double* advection, const double* diffusion, const double* absorption,
    const index_t* boundary_kind, const index_t* boundary_sources,
    const double* width_r, const double* width_z, const double* rh, double dt,
    double* out, double* losses_out);

namespace sn {

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();
constexpr int SN_TABLE = 4;   // E/N が係数表の範囲外（Python の RuntimeError）
constexpr int SN_REJECT = 5;  // 刻みの棄却・状態の異常（Python の TimestepError）

struct Failure {
  int status;
  std::string message;
};

[[noreturn]] void fail(int status, const std::string& message) { throw Failure{status, message}; }

double now() {
#ifdef _OPENMP
  return omp_get_wtime();
#else
  return 0.;
#endif
}

// 表の区間番号 j（xp[j] <= x < xp[j+1]）。前回の番号 guess が使えればそのまま返す。
// x >= xp[n-1] なら n-1、x < xp[0] なら -1。
inline index_t locate(double x, const double* xp, index_t n, index_t guess) {
  if (guess >= 0 && guess < n - 1 && xp[guess] <= x && x < xp[guess + 1]) return guess;
  if (x >= xp[n - 1]) return n - 1;
  if (x < xp[0]) return -1;
  return static_cast<index_t>(std::upper_bound(xp, xp + n, x) - xp) - 1;
}

// np.interp と同じ規則（区間の傾きで補間、節点と右端は表の値、NaN なら右の節点から）。
inline double interp_at(double x, index_t j, const double* xp, index_t n, const double* fp, index_t stride) {
  if (j < 0) return fp[0];
  if (j >= n - 1) return fp[(n - 1)*stride];
  if (xp[j] == x) return fp[j*stride];
  const double y0 = fp[j*stride], y1 = fp[(j + 1)*stride];
  const double slope = (y1 - y0)/(xp[j + 1] - xp[j]);
  double value = slope*(x - xp[j]) + y0;
  if (std::isnan(value)) {
    value = slope*(x - xp[j + 1]) + y1;
    if (std::isnan(value) && y0 == y1) value = y0;
  }
  return value;
}

inline double power_of(double d, int power) {
  return power == 1 ? d : (power == 2 ? d*d : std::pow(d, static_cast<double>(power)));
}

void copy_parallel(const std::vector<double>& from, std::vector<double>& to) {
  to.resize(from.size());
  const index_t n = static_cast<index_t>(from.size());
  const double* a = from.data();
  double* b = to.data();
#pragma omp parallel for schedule(static)
  for (index_t k = 0; k < n; ++k) b[k] = a[k];
}

using Factors = std::vector<std::pair<index_t, int>>;  // (化学種, 次数)

}  // namespace

class Engine {
 public:
  std::map<std::string, std::vector<double>> f64;
  std::map<std::string, std::vector<index_t>> i64;
  std::map<std::string, std::vector<std::uint8_t>> u8;
  std::map<std::string, double> scalars;
  std::string message;
  std::vector<double> timers = std::vector<double>(16, 0.);  // 段階ごとの累積時間 [s]

  void initialize();
  void prepare(double time, double voltage, double implicit_dt, double* out);
  void advance(double dt, int max_retries, double dt_min, double* out);
  void diagnostics(double* out) const;
  const std::vector<double>& output(const std::string& name) const;
  void load_densities(const double* values);

 private:
  const std::vector<double>& F(const char* name, index_t size) const;
  const std::vector<index_t>& I(const char* name, index_t size) const;
  const std::vector<std::uint8_t>& U(const char* name, index_t size) const;
  double S(const char* name) const;

  void validate_densities() const;
  void charge_density();
  void solve_poisson(double time, double voltage);
  void build_semi_implicit(double voltage, double dt);
  double conduction_at(index_t f, double maximum_mobility) const;
  double maximum_face_mobility() const;
  void electric_field(double voltage);
  void transport_coefficients();
  void reaction_coefficients();
  void photoionization();
  void prepare_transport();
  double dielectric_limit() const;
  double chemistry_limit() const;
  double maximum_frequency() const;
  bool try_step(double dt, std::string& reason);
  void apply_reactions(double dt, int& bad);
  void range_error(double field) const;
  double mass_action(double coefficient, index_t c, const Factors& factors) const {
    for (const auto& f : factors) coefficient = coefficient*power_of(densities_[f.first*n_ + c], f.second);
    return coefficient;
  }
  std::unique_ptr<Multigrid> build_multigrid(const std::vector<double>& conductance,
                                             const std::vector<double>& diagonal,
                                             const std::vector<double>* boundary_rate) const;

  // 寸法
  index_t nr_ = 0, nz_ = 0, n_ = 0, nf_ = 0, n_axial_ = 0, ns_ = 0, nreact_ = 0, ntable_ = 0;
  // 入力配列への参照（initialize で固定）
  const double *volume_ = nullptr, *area_ = nullptr, *distance_ = nullptr, *field_distance_ = nullptr;
  const double *dr_ = nullptr, *dz_ = nullptr, *rh_ = nullptr;
  const index_t *low_ = nullptr, *high_ = nullptr, *boundary_kind_ = nullptr, *boundary_sources_ = nullptr;
  const std::uint8_t *gas_ = nullptr, *low_gas_ = nullptr, *high_gas_ = nullptr, *interior_ = nullptr;
  // 接地平板で電子・イオンを法線勾配0にする面（plate_species_neumann）
  const std::uint8_t* plate_neumann_ = nullptr;
  std::vector<index_t> plate_faces_;
  const std::uint8_t *reaction_mask_ = nullptr, *field_mask_ = nullptr, *fixed_ = nullptr, *centered_ = nullptr;
  const double *unit_boundary_ = nullptr, *coefficient_area_ = nullptr;
  const double *p_source_ = nullptr, *laplace_cells_ = nullptr, *laplace_face_ = nullptr, *laplace_gradient_ = nullptr;
  const double *table_field_ = nullptr, *table_mobility_ = nullptr, *table_diffusion_ = nullptr, *table_rates_ = nullptr;
  std::vector<index_t> radial_ids_, axial_ids_;  // 輸送核用の C 順の面番号表
  bool uniform_r_ = true, uniform_z_ = true;
  // 定数
  double scale_ = 0., density_ = 0., e_over_eps_ = 0., charge_unit_ = 0.;
  bool split_ = false;
  double photo_tolerance_ = 1e-10;
  double poisson_tolerance_ = 1e-10, background_ = 0., config_dt_ = 1., f_n2_ = 0., f_o2_ = 0.;
  double chemistry_fraction_ = .1, photo_yield_ = 0., ion_field_scale_ = 0.;
  index_t i_o2_ = 2, i_n2p_ = 3, i_o2p_ = 4;
  // 化学機構（Python の _factors / _changes / _loss_factors / _photoionizing と同じ並び）
  std::vector<Factors> factors_;
  std::vector<std::vector<std::pair<index_t, index_t>>> changes_;  // 種ごとの (反応, 化学量論)
  struct LossTerm { index_t reaction; index_t nu; Factors factors; };
  std::vector<std::vector<LossTerm>> loss_terms_;
  std::vector<std::pair<index_t, double>> photoionizing_;
  std::vector<index_t> charged_;  // 電荷を持つ種（順番どおり）
  std::vector<index_t> charges_;
  std::vector<std::uint8_t> analytic_;
  std::vector<double> exp_v1_;
  std::vector<double> ion_mobility_;  // 種ごとの sign(charge)*移動度（0 は静止）
  std::vector<index_t> moving_ions_;
  // 吸収面のなだれ係数（electrode_avalanche_flux。Python の ElectronTransport._avalanche_gain）
  bool avalanche_ = false;
  std::vector<double> gain_;
  std::vector<index_t> absorbing_, absorbing_donor_;
  std::vector<double> absorbing_sign_, absorbing_width_;
  struct ElectronTerm { index_t reaction; int nu; Factors factors; };
  std::vector<ElectronTerm> electron_terms_;  // 電子を反応物とする反応（電子を1つ除いた密度因子）
  void avalanche_gain();
  // 状態（C++ 側の正本）
  std::vector<double> densities_, saved_;
  std::vector<double> rho_, phi_, space_charge_, ex_, ey_, abs_e_, de_, photo_rate_, impact_;
  std::vector<double> face_field_, face_mobility_, face_velocity_, rates_, coefficient_;
  std::vector<double> advection_, diffusion_, absorption_, transport_tmp_;
  std::vector<index_t> face_slot_, cell_slot_;  // 係数表の区間番号のキャッシュ
  std::vector<std::vector<double>> ion_flows_;
  double transport_limit_ = INF, diffusion_limit_ = INF, ion_limit_ = INF;
  double losses_[3] = {0., 0., 0.};
  double step_start_ = 0.;
  // Poisson
  std::unique_ptr<Multigrid> poisson_;
  // 半陰的 Poisson（毎刻み係数が変わるので、そのたびに階層を作り直す）
  bool semi_implicit_ = false, implicit_active_ = false;
  const double *p_conductance_ = nullptr, *p_rate_ = nullptr, *p_diagonal_ = nullptr, *p_flux_rate_ = nullptr;
  std::vector<double> implicit_factor_, implicit_conductance_, implicit_rate_, implicit_diagonal_, implicit_source_;
  std::vector<std::vector<double>> history_;  // 直近 3 回の解（新しい順）
  std::vector<double> history_time_;
  std::vector<double> poisson_x_, poisson_b_;
  int poisson_iterations_ = 0;
  // 光電離
  std::vector<std::unique_ptr<Multigrid>> photo_;
  std::vector<std::vector<double>> photo_solution_;
  std::vector<double> photo_weight3_, photo_rhs_;
  int photo_iterations_ = 0;
};

const std::vector<double>& Engine::F(const char* name, index_t size) const {
  auto it = f64.find(name);
  if (it == f64.end()) fail(SN_INVALID, std::string("missing array ") + name);
  if (size >= 0 && static_cast<index_t>(it->second.size()) != size)
    fail(SN_INVALID, std::string("wrong size for ") + name);
  return it->second;
}

const std::vector<index_t>& Engine::I(const char* name, index_t size) const {
  auto it = i64.find(name);
  if (it == i64.end()) fail(SN_INVALID, std::string("missing array ") + name);
  if (size >= 0 && static_cast<index_t>(it->second.size()) != size)
    fail(SN_INVALID, std::string("wrong size for ") + name);
  return it->second;
}

const std::vector<std::uint8_t>& Engine::U(const char* name, index_t size) const {
  auto it = u8.find(name);
  if (it == u8.end()) fail(SN_INVALID, std::string("missing array ") + name);
  if (size >= 0 && static_cast<index_t>(it->second.size()) != size)
    fail(SN_INVALID, std::string("wrong size for ") + name);
  return it->second;
}

double Engine::S(const char* name) const {
  auto it = scalars.find(name);
  if (it == scalars.end()) fail(SN_INVALID, std::string("missing scalar ") + name);
  return it->second;
}

std::unique_ptr<Multigrid> Engine::build_multigrid(const std::vector<double>& conductance,
                                                   const std::vector<double>& diagonal,
                                                   const std::vector<double>* boundary_rate) const {
  const index_t nr = nr_, nz = nz_;
  std::vector<double> cr((nr - 1)*nz), cz(nr*(nz - 1));
  for (index_t j = 0; j < nz; ++j)
    for (index_t i = 0; i + 1 < nr; ++i) cr[i + (nr - 1)*j] = conductance[n_axial_ + (i + 1) + (nr + 1)*j];
  for (index_t j = 0; j + 1 < nz; ++j)
    for (index_t i = 0; i < nr; ++i) cz[i + nr*j] = conductance[i + nr*(j + 1)];
  std::vector<double> br, bz;
  if (boundary_rate) {
    const std::vector<double>& rate = *boundary_rate;
    br.assign(n_, 0.);
    bz.assign(n_, 0.);
    for (index_t j = 0; j < nz; ++j) {
      for (index_t i = 0; i < nr; ++i) {
        const index_t c = i + nr*j;
        br[c] = rate[n_axial_ + i + (nr + 1)*j] + rate[n_axial_ + i + 1 + (nr + 1)*j];
        bz[c] = rate[i + nr*j] + rate[i + nr*(j + 1)];
      }
    }
  }
  const std::vector<double>& r_faces = F("r_faces", nr + 1);
  const std::vector<double>& z_faces = F("z_faces", nz + 1);
  return std::make_unique<Multigrid>(nr, nz, cr.data(), cz.data(), diagonal.data(), gas_,
                                     r_faces.data(), z_faces.data(),
                                     boundary_rate ? br.data() : nullptr,
                                     boundary_rate ? bz.data() : nullptr);
}

void Engine::initialize() {
  nr_ = static_cast<index_t>(S("nr"));
  nz_ = static_cast<index_t>(S("nz"));
  ns_ = static_cast<index_t>(S("n_species"));
  nreact_ = static_cast<index_t>(S("n_reactions"));
  n_ = nr_*nz_;
  n_axial_ = nr_*(nz_ + 1);
  nf_ = n_axial_ + (nr_ + 1)*nz_;
  volume_ = F("volume", n_).data();
  area_ = F("area", nf_).data();
  distance_ = F("distance", nf_).data();
  field_distance_ = F("field_distance", nf_).data();  // Poisson・面電場の距離（切断セルでは輸送と異なる）
  dr_ = F("dr", nr_).data();
  dz_ = F("dz", nz_).data();
  rh_ = F("rh", nr_).data();
  low_ = I("low", nf_).data();
  high_ = I("high", nf_).data();
  boundary_kind_ = I("boundary_kind", nf_).data();
  boundary_sources_ = I("boundary_sources", nf_).data();
  gas_ = U("gas", n_).data();
  low_gas_ = U("low_gas", nf_).data();
  high_gas_ = U("high_gas", nf_).data();
  interior_ = U("interior", nf_).data();
  plate_neumann_ = U("plate_neumann", nf_).data();
  plate_faces_.clear();
  for (index_t f = 0; f < nf_; ++f) if (plate_neumann_[f]) plate_faces_.push_back(f);
  reaction_mask_ = U("reaction_mask", n_).data();
  field_mask_ = U("field_mask", nf_).data();
  fixed_ = U("fixed_faces", nf_).data();
  centered_ = U("centered", 2*n_).data();
  unit_boundary_ = F("unit_boundary", nf_).data();
  coefficient_area_ = F("coefficient_area", nf_).data();

  radial_ids_.resize((nr_ + 1)*nz_);
  axial_ids_.resize(nr_*(nz_ + 1));
  for (index_t i = 0; i <= nr_; ++i)
    for (index_t j = 0; j < nz_; ++j) radial_ids_[i*nz_ + j] = n_axial_ + i + (nr_ + 1)*j;
  for (index_t k = 0; k < nr_; ++k)
    for (index_t m = 0; m <= nz_; ++m) axial_ids_[k*(nz_ + 1) + m] = k + nr_*m;
  uniform_r_ = std::all_of(dr_, dr_ + nr_, [&](double w) { return w == dr_[0]; });
  uniform_z_ = std::all_of(dz_, dz_ + nz_, [&](double w) { return w == dz_[0]; });

  scale_ = S("scale");
  density_ = S("molecular_density");
  e_over_eps_ = S("e_over_eps");
  charge_unit_ = S("elementary_charge");
  split_ = S("split") != 0.;
  poisson_tolerance_ = S("poisson_tolerance");
  photo_tolerance_ = S("photo_tolerance");
  background_ = S("background_ionization");
  config_dt_ = S("config_dt");
  chemistry_fraction_ = S("chemistry_fraction");
  f_n2_ = S("nitrogen_fraction");
  f_o2_ = S("oxygen_fraction");
  photo_yield_ = S("photo_yield");
  ion_field_scale_ = S("ion_field_scale");
  i_o2_ = static_cast<index_t>(S("index_o2"));
  i_n2p_ = static_cast<index_t>(S("index_n2p"));
  i_o2p_ = static_cast<index_t>(S("index_o2p"));

  // 係数表
  ntable_ = static_cast<index_t>(F("table_field", -1).size());
  table_field_ = F("table_field", ntable_).data();
  table_mobility_ = F("table_mobility", ntable_).data();
  table_diffusion_ = F("table_diffusion", ntable_).data();
  table_rates_ = F("table_rates", ntable_*nreact_).data();
  exp_v1_ = F("exp_v1", 3*nreact_);
  analytic_ = U("analytic", nreact_);
  // 化学機構
  const std::vector<index_t>& orders = I("orders", nreact_*ns_);
  const std::vector<index_t>& net = I("net", nreact_*ns_);
  const std::vector<double>& photo_weight = F("photo_weight", nreact_);
  charges_ = I("charges", ns_);
  charged_.clear();
  for (index_t s = 0; s < ns_; ++s) if (charges_[s]) charged_.push_back(s);
  factors_.assign(nreact_, {});
  photoionizing_.clear();
  for (index_t r = 0; r < nreact_; ++r) {
    for (index_t s = 0; s < ns_; ++s)
      if (orders[r*ns_ + s]) factors_[r].emplace_back(s, static_cast<int>(orders[r*ns_ + s]));
    if (photo_weight[r] != 0.) photoionizing_.emplace_back(r, photo_weight[r]);
  }
  changes_.assign(ns_, {});
  loss_terms_.clear();
  for (index_t s = 0; s < ns_; ++s) {
    std::vector<LossTerm> terms;
    for (index_t r = 0; r < nreact_; ++r) {
      const index_t nu = net[r*ns_ + s];
      if (nu == 0) continue;
      changes_[s].emplace_back(r, nu);
      if (nu < 0 || (s == 0 && orders[r*ns_ + s] > 0)) {
        Factors reduced;
        for (index_t q = 0; q < ns_; ++q) {
          const index_t power = orders[r*ns_ + q] - (q == s ? 1 : 0);
          if (power) reduced.emplace_back(q, static_cast<int>(power));
        }
        terms.push_back({r, nu < 0 ? -nu : nu, reduced});
      }
    }
    if (!terms.empty()) loss_terms_.push_back(std::move(terms));
  }
  if (loss_terms_.empty()) fail(SN_INVALID, "chemistry mechanism has no loss terms");
  electron_terms_.clear();
  for (index_t r = 0; r < nreact_; ++r) {
    if (orders[r*ns_] <= 0 || net[r*ns_] == 0) continue;
    Factors reduced;
    for (index_t q = 0; q < ns_; ++q) {
      const index_t power = orders[r*ns_ + q] - (q == 0 ? 1 : 0);
      if (power) reduced.emplace_back(q, static_cast<int>(power));
    }
    electron_terms_.push_back({r, static_cast<int>(net[r*ns_]), reduced});
  }
  avalanche_ = S("avalanche_flux") != 0.;
  gain_.assign(nf_, 1.);
  if (avalanche_) {
    absorbing_ = I("absorbing_faces", -1);
    const index_t m = static_cast<index_t>(absorbing_.size());
    absorbing_donor_ = I("absorbing_donor", m);
    absorbing_sign_ = F("absorbing_sign", m);
    absorbing_width_ = F("absorbing_width", m);
  }
  ion_mobility_ = F("ion_mobility", ns_);
  moving_ions_.clear();
  for (index_t s = 0; s < ns_; ++s) if (ion_mobility_[s] != 0.) moving_ions_.push_back(s);

  // Poisson（電極・境界は対角に入っている。境界係数で粗格子の境界項を縮める）
  const std::vector<double>& p_rate = F("p_boundary_rate", nf_);
  poisson_ = build_multigrid(F("p_conductance", nf_), F("p_diagonal", n_), &p_rate);
  p_source_ = F("p_source", n_).data();
  semi_implicit_ = S("semi_implicit") != 0.;
  implicit_active_ = false;
  if (semi_implicit_) {
    p_conductance_ = F("p_conductance", nf_).data();
    p_rate_ = p_rate.data();
    p_diagonal_ = F("p_diagonal", n_).data();
    p_flux_rate_ = F("p_flux_rate", nf_).data();
    for (std::vector<double>* v : {&implicit_factor_, &implicit_conductance_, &implicit_rate_}) v->assign(nf_, 0.);
    for (std::vector<double>* v : {&implicit_diagonal_, &implicit_source_}) v->assign(n_, 0.);
  }
  laplace_cells_ = F("laplace_cells", n_).data();
  laplace_face_ = F("laplace_face_field", nf_).data();
  laplace_gradient_ = F("laplace_gradient", nf_).data();

  // 光電離（3 項 Helmholtz）。対角 = 壁 + κ²V + 開放面の Robin 項（気体側のセルだけ）。
  const std::vector<double>& absorption = F("photo_absorption", 3);
  photo_weight3_ = F("photo_amplitude", 3);
  photo_.clear();
  photo_solution_.assign(3, std::vector<double>(n_, 0.));
  photo_rhs_.assign(n_, 0.);
  if (photo_yield_ > 0. && !photoionizing_.empty()) {
    const std::vector<double>& conductance = F("photo_conductance", nf_);
    const std::vector<double>& wall = F("photo_wall_rate", nf_);
    const std::vector<double>& open_area = F("photo_open_area", nf_);
    for (int k = 0; k < 3; ++k) {
      const double kappa = absorption[k];
      std::vector<double> rate(nf_), diagonal(n_, 1.);
      for (index_t f = 0; f < nf_; ++f) rate[f] = wall[f] + open_area[f]*kappa/(1. + kappa*distance_[f]);
      for (index_t c = 0; c < n_; ++c) if (gas_[c]) diagonal[c] = kappa*kappa*volume_[c];
      for (index_t f = 0; f < nf_; ++f) {
        if (rate[f] == 0.) continue;
        if (low_[f] >= 0 && low_gas_[f]) diagonal[low_[f]] += rate[f];
        if (high_[f] >= 0 && high_gas_[f]) diagonal[high_[f]] += rate[f];
      }
      photo_.push_back(build_multigrid(conductance, diagonal, &rate));
    }
  }

  // 状態
  densities_ = F("densities", ns_*n_);
  saved_.assign(ns_*n_, 0.);
  for (std::vector<double>* v : {&rho_, &phi_, &space_charge_, &ex_, &ey_, &abs_e_, &de_, &photo_rate_,
                                 &impact_, &transport_tmp_, &poisson_x_, &poisson_b_, &coefficient_}) {
    v->assign(n_, 0.);
  }
  for (std::vector<double>* v : {&face_field_, &face_mobility_, &face_velocity_, &advection_,
                                 &diffusion_, &absorption_}) {
    v->assign(nf_, 0.);
  }
  // 半陰的 Poisson は直前の面移動度を使うので、初回は state の値から始める。
  if (f64.count("face_mobility")) face_mobility_ = F("face_mobility", nf_);
  rates_.assign(nreact_*n_, 0.);
  face_slot_.assign(nf_, 0);
  cell_slot_.assign(n_, 0);
  history_.clear();
  history_time_.clear();
  losses_[0] = losses_[1] = losses_[2] = 0.;
  if (f64.count("electron_losses")) {
    const std::vector<double>& l = F("electron_losses", 3);
    for (int k = 0; k < 3; ++k) losses_[k] = l[k];
  }
}

void Engine::load_densities(const double* values) {
  std::copy(values, values + ns_*n_, densities_.begin());
}

void Engine::validate_densities() const {
  int invalid = 0, inside = 0;
  const double* d = densities_.data();
  const index_t n = n_, ns = ns_;
#pragma omp parallel for reduction(|: invalid, inside) schedule(static)
  for (index_t c = 0; c < n; ++c) {
    const bool gas = gas_[c] != 0;
    for (index_t s = 0; s < ns; ++s) {
      const double v = d[s*n + c];
      if (!(std::isfinite(v) && v >= 0.)) invalid |= 1;
      if (!gas && v != 0.) inside |= 1;
    }
  }
  if (invalid || inside) {
    for (index_t s = 0; s < ns; ++s) {
      for (index_t c = 0; c < n; ++c) {
        const double v = d[s*n + c];
        if (!(std::isfinite(v) && v >= 0.)) fail(SN_REJECT, "invalid density: species " + std::to_string(s));
      }
    }
    for (index_t s = 0; s < ns; ++s) {
      for (index_t c = 0; c < n; ++c) {
        if (!gas_[c] && d[s*n + c] != 0.) fail(SN_REJECT, "density inside electrode: species " + std::to_string(s));
      }
    }
  }
}

void Engine::charge_density() {
  const double* d = densities_.data();
#pragma omp parallel for schedule(static)
  for (index_t c = 0; c < n_; ++c) {
    double net = 0.;
    for (index_t s : charged_) net += static_cast<double>(charges_[s])*d[s*n_ + c];
    rho_[c] = gas_[c] ? e_over_eps_*net : 0.;
  }
}

// 半陰的 Poisson（Python の PoissonSolver._semi_implicit_system と同じ）: 面係数 c = dt σ/ε₀ を
// 気体に接する面の結合に (1 + c) で掛けた行列で階層を作り直し、体積積分した右辺の境界・解析場の
// 部分 implicit_source_ を作る。
void Engine::build_semi_implicit(double voltage, double dt) {
  const double maximum_mobility = maximum_face_mobility();
  const double scale = dt*e_over_eps_;
  int bad = 0;
#pragma omp parallel for reduction(|: bad) schedule(static)
  for (index_t f = 0; f < nf_; ++f) {
    const double factor = scale*conduction_at(f, maximum_mobility);
    if (!std::isfinite(factor)) bad |= 1;
    implicit_factor_[f] = factor;
    implicit_conductance_[f] = p_conductance_[f]*(1. + factor);
    implicit_rate_[f] = p_rate_[f]*(1. + factor);
  }
  if (bad) fail(SN_SOLVER, "nonfinite semi-implicit Poisson coefficient");
  const double boundary_voltage = split_ ? 0. : voltage;
  std::fill(implicit_diagonal_.begin(), implicit_diagonal_.end(), 0.);
  std::fill(implicit_source_.begin(), implicit_source_.end(), 0.);
  for (index_t f = 0; f < nf_; ++f) {
    const double weight = 1. + implicit_factor_[f];
    const double rate = implicit_rate_[f];
    const double boundary = rate*unit_boundary_[f] + p_flux_rate_[f]*weight;
    const double flux = split_ ? implicit_factor_[f]*laplace_face_[f]*area_[f] : 0.;
    const index_t lo = low_[f], hi = high_[f];
    if (lo >= 0) {
      implicit_diagonal_[lo] += rate;
      implicit_source_[lo] += boundary_voltage*boundary - voltage*flux;
    }
    if (hi >= 0) {
      implicit_diagonal_[hi] += rate;
      implicit_source_[hi] += boundary_voltage*boundary + voltage*flux;
    }
  }
  for (index_t c = 0; c < n_; ++c) {
    if (!gas_[c]) {
      implicit_diagonal_[c] = p_diagonal_[c];
      implicit_source_[c] = boundary_voltage*p_diagonal_[c];
    }
  }
  poisson_ = build_multigrid(implicit_conductance_, implicit_diagonal_, &implicit_rate_);
  implicit_active_ = true;
}

void Engine::solve_poisson(double time, double voltage) {
  const double boundary_voltage = split_ ? 0. : voltage;
  int bad = 0;
  if (implicit_active_) {
#pragma omp parallel for reduction(|: bad) schedule(static)
    for (index_t c = 0; c < n_; ++c) {
      poisson_b_[c] = (gas_[c] ? rho_[c]*volume_[c] : 0.) + implicit_source_[c];
      if (!std::isfinite(poisson_b_[c])) bad |= 1;
    }
  } else {
#pragma omp parallel for reduction(|: bad) schedule(static)
    for (index_t c = 0; c < n_; ++c) {
      poisson_b_[c] = ((gas_[c] ? rho_[c] : 0.) + boundary_voltage*p_source_[c])*volume_[c];
      if (!std::isfinite(poisson_b_[c])) bad |= 1;
    }
  }
  if (!std::isfinite(voltage) || bad) fail(SN_SOLVER, "nonfinite Poisson right-hand side");
  // 初期値: 直近の解の時間外挿（2 次まで）。時刻が重なる場合は次数を下げる。
  const std::size_t count = history_.size();
  if (count == 0) {
    std::fill(poisson_x_.begin(), poisson_x_.end(), 0.);
  } else {
    double w[3] = {1., 0., 0.};
    const double t0 = history_time_[0];
    if (count >= 3 && history_time_[1] != t0 && history_time_[2] != t0
        && history_time_[1] != history_time_[2] && time != t0) {
      const double t1 = history_time_[1], t2 = history_time_[2];
      w[0] = (time - t1)*(time - t2)/((t0 - t1)*(t0 - t2));
      w[1] = (time - t0)*(time - t2)/((t1 - t0)*(t1 - t2));
      w[2] = (time - t0)*(time - t1)/((t2 - t0)*(t2 - t1));
    } else if (count >= 2 && history_time_[1] != t0 && time != t0) {
      const double t1 = history_time_[1];
      w[0] = (time - t1)/(t0 - t1);
      w[1] = (time - t0)/(t1 - t0);
    }
    const std::size_t used = w[2] != 0. ? 3 : (w[1] != 0. ? 2 : 1);
#pragma omp parallel for schedule(static)
    for (index_t c = 0; c < n_; ++c) {
      double v = 0.;
      for (std::size_t k = 0; k < used; ++k) v += w[k]*history_[k][c];
      poisson_x_[c] = v;
    }
  }
  int iterations = 0;
  double residual = 0.;
  const int status = poisson_->solve(poisson_b_.data(), poisson_x_.data(), poisson_tolerance_, 2000,
                                     &iterations, &residual);
  poisson_iterations_ = iterations;
  if (status != SN_OK) {
    char buffer[96];
    std::snprintf(buffer, sizeof buffer, "%.3e after %d iterations (tolerance %.1e)", residual, iterations,
                  poisson_tolerance_);
    fail(SN_SOLVER, std::string("Poisson multigrid failed residual check: ") + buffer);
  }
  // 履歴（新しい順に 3 個まで。古い配列を使い回す）
  if (!history_.empty() && history_time_[0] == time) {
    copy_parallel(poisson_x_, history_[0]);
  } else {
    std::vector<double> oldest;
    if (history_.size() == 3) {
      oldest = std::move(history_.back());
      history_.pop_back();
      history_time_.pop_back();
    }
    copy_parallel(poisson_x_, oldest);
    history_.insert(history_.begin(), std::move(oldest));
    history_time_.insert(history_time_.begin(), time);
  }
#pragma omp parallel for schedule(static)
  for (index_t c = 0; c < n_; ++c) {
    double value = poisson_x_[c];
    if (split_) {
      if (!gas_[c]) value = 0.;
      space_charge_[c] = value;
      value += voltage*laplace_cells_[c];
    }
    phi_[c] = gas_[c] ? value : voltage;
  }
}

void Engine::electric_field(double voltage) {
  const double boundary_voltage = split_ ? 0. : voltage;
  const double* u = split_ ? space_charge_.data() : phi_.data();
  const double scale = scale_;
#pragma omp parallel for schedule(static)
  for (index_t f = 0; f < nf_; ++f) {
    const index_t lo = low_[f], hi = high_[f];
    const double boundary = unit_boundary_[f]*boundary_voltage;
    double left = lo >= 0 ? u[lo] : 0., right = hi >= 0 ? u[hi] : 0.;
    if (!low_gas_[f]) left = boundary;
    if (!high_gas_[f]) right = boundary;
    double value = -(right - left)/(field_distance_[f]*scale);
    value *= field_mask_[f] ? 1. : 0.;
    const bool pinned = fixed_[f] != 0;
    if (split_) {
      if (pinned) value = 0.;
      value += voltage*laplace_face_[f]/scale;
    } else if (pinned) {
      value = -voltage*laplace_gradient_[f]/scale;
    }
    face_field_[f] = value;
  }
  const index_t nr = nr_, na = n_axial_;
#pragma omp parallel for schedule(static)
  for (index_t j = 0; j < nz_; ++j) {
    for (index_t i = 0; i < nr; ++i) {
      const index_t c = i + nr*j;
      const double g = gas_[c] ? 1. : 0.;
      const double er0 = face_field_[na + i + (nr + 1)*j], er1 = face_field_[na + i + 1 + (nr + 1)*j];
      const double ez0 = face_field_[i + nr*j], ez1 = face_field_[i + nr*(j + 1)];
      ex_[c] = .5*(er0 + er1)*g;
      ey_[c] = .5*(ez0 + ez1)*g;
      abs_e_[c] = std::hypot(ex_[c], ey_[c]);
    }
  }
}

void Engine::range_error(double field) const {
  if (!(std::isfinite(field) && field >= 0.))
    fail(SN_TABLE, "electron coefficient table requires finite, nonnegative E/N [Td]");
  fail(SN_TABLE, "E/N " + std::to_string(field) + " Td exceeds table maximum "
                     + std::to_string(table_field_[ntable_ - 1]) + " Td; regenerate the table for this range");
}

void Engine::transport_coefficients() {
  // 面に垂直な電場成分と、隣のセル中心値から補間した接線成分で |E| を作る（_tangential_faces）。
  const index_t nr = nr_, nz = nz_, na = n_axial_, m = ntable_;
  const double* xp = table_field_;
  const double maximum = xp[m - 1];
  const double density = density_;
  int bad = 0;
  double worst = 0.;
#pragma omp parallel
  {
    int local_bad = 0;
    double local_worst = 0.;
    auto mobility_at = [&](index_t f, double magnitude) {
      double mobility = 0.;
      if ((low_gas_[f] || high_gas_[f]) && area_[f] > 0.) {
        if (!(std::isfinite(magnitude) && magnitude >= 0. && magnitude <= maximum)) {
          local_bad |= 1;
          if (!(magnitude <= local_worst)) local_worst = magnitude;
        } else {
          const index_t j = locate(magnitude, xp, m, face_slot_[f]);
          face_slot_[f] = j;
          mobility = interp_at(magnitude, j, xp, m, table_mobility_, 1)/density;
        }
      }
      return mobility;
    };
    // 半径面 (i, j)、i = 0..nr: ey を r 方向に補間
#pragma omp for schedule(static)
    for (index_t j = 0; j < nz; ++j) {
      for (index_t i = 0; i <= nr; ++i) {
        const index_t f = na + i + (nr + 1)*j;
        double tangential;
        if (i == 0) {
          tangential = ey_[nr*j];
        } else if (i == nr) {
          const double v1 = ey_[(nr - 1) + nr*j], v0 = ey_[(nr - 2) + nr*j];
          double extrapolated;
          if (uniform_r_) {
            extrapolated = 1.5*v1 - .5*v0;
          } else {
            const double slope = (v1 - v0)/(.5*(dr_[nr - 1] + dr_[nr - 2]));
            extrapolated = v1 + .5*dr_[nr - 1]*slope;
          }
          tangential = (gas_[(nr - 2) + nr*j] ? extrapolated : v1)*(gas_[(nr - 1) + nr*j] ? 1. : 0.);
        } else if (!interior_[f]) {
          tangential = 0.;
        } else {
          const double a = ey_[(i - 1) + nr*j], b = ey_[i + nr*j];
          if (uniform_r_) {
            tangential = .5*(a + b);
          } else {
            const double lo = .5*dr_[i - 1], hi = .5*dr_[i];
            tangential = (a*hi + b*lo)/(lo + hi);
          }
        }
        double mobility = mobility_at(f, std::hypot(face_field_[f], tangential));
        if (i == 0) mobility = 0.;
        face_mobility_[f] = mobility;
      }
    }
    // 軸方向面 (k, m)、m = 0..nz: ex を z 方向に補間（下端 m = 0 は 0）
#pragma omp for schedule(static)
    for (index_t q = 0; q <= nz; ++q) {
      for (index_t k = 0; k < nr; ++k) {
        const index_t f = k + nr*q;
        double tangential;
        if (q == 0) {
          tangential = 0.;
        } else if (q == nz) {
          const double v1 = ex_[k + nr*(nz - 1)], v0 = ex_[k + nr*(nz - 2)];
          double extrapolated;
          if (uniform_z_) {
            extrapolated = 1.5*v1 - .5*v0;
          } else {
            const double slope = (v1 - v0)/(.5*(dz_[nz - 1] + dz_[nz - 2]));
            extrapolated = v1 + .5*dz_[nz - 1]*slope;
          }
          tangential = (gas_[k + nr*(nz - 2)] ? extrapolated : v1)*(gas_[k + nr*(nz - 1)] ? 1. : 0.);
        } else if (!interior_[f]) {
          tangential = 0.;
        } else {
          const double a = ex_[k + nr*(q - 1)], b = ex_[k + nr*q];
          if (uniform_z_) {
            tangential = .5*(a + b);
          } else {
            const double lo = .5*dz_[q - 1], hi = .5*dz_[q];
            tangential = (a*hi + b*lo)/(lo + hi);
          }
        }
        face_mobility_[f] = mobility_at(f, std::hypot(tangential, face_field_[f]));
      }
    }
    // 拡散係数（気体セル）。区間番号は反応係数でも使う。
#pragma omp for schedule(static)
    for (index_t c = 0; c < n_; ++c) {
      double value = 0.;
      if (gas_[c]) {
        const double e = abs_e_[c];
        if (!(std::isfinite(e) && e >= 0. && e <= maximum)) {
          local_bad |= 1;
          if (!(e <= local_worst)) local_worst = e;
        } else {
          const index_t j = locate(e, xp, m, cell_slot_[c]);
          cell_slot_[c] = j;
          value = interp_at(e, j, xp, m, table_diffusion_, 1)/density;
        }
      }
      de_[c] = value;
    }
#pragma omp critical(sn_engine_table)
    {
      bad |= local_bad;
      if (!(local_worst <= worst)) worst = local_worst;
    }
  }
  if (bad) range_error(worst);
  const double scale = scale_;
#pragma omp parallel for schedule(static)
  for (index_t f = 0; f < nf_; ++f) face_velocity_[f] = -face_mobility_[f]*face_field_[f]*scale;
}

void Engine::reaction_coefficients() {
  const index_t R = nreact_, m = ntable_;
  const double* xp = table_field_;
  const double maximum = xp[m - 1];
  int bad = 0;
  double worst = 0.;
#pragma omp parallel
  {
    int local_bad = 0;
    double local_worst = 0.;
#pragma omp for schedule(static)
    for (index_t c = 0; c < n_; ++c) {
      if (!reaction_mask_[c]) {
        for (index_t r = 0; r < R; ++r) rates_[r*n_ + c] = 0.;
        continue;
      }
      const double e = abs_e_[c];
      if (!(std::isfinite(e) && e >= 0. && e <= maximum)) {
        local_bad |= 1;
        if (!(e <= local_worst)) local_worst = e;
        continue;
      }
      const index_t j = locate(e, xp, m, cell_slot_[c]);
      cell_slot_[c] = j;
      for (index_t r = 0; r < R; ++r) {
        double value;
        if (analytic_[r]) {
          const double c1 = exp_v1_[3*r], c2 = exp_v1_[3*r + 1], c3 = exp_v1_[3*r + 2];
          const double q = c2/(c3 + e);
          value = c1*std::exp(-(q*q));
        } else {
          value = interp_at(e, j, xp, m, table_rates_ + r, R);
        }
        rates_[r*n_ + c] = value;
      }
    }
#pragma omp critical(sn_engine_table)
    {
      bad |= local_bad;
      if (!(local_worst <= worst)) worst = local_worst;
    }
  }
  if (bad) range_error(worst);
}

void Engine::photoionization() {
  photo_iterations_ = 0;
  if (photo_.empty()) {
    std::fill(photo_rate_.begin(), photo_rate_.end(), 0.);
    return;
  }
  // 衝突電離源（photoionizing 反応の和）
  int bad = 0, any = 0;
#pragma omp parallel for reduction(|: bad, any) schedule(static)
  for (index_t c = 0; c < n_; ++c) {
    double value = 0.;
    for (const auto& entry : photoionizing_) {
      value = value + entry.second*mass_action(rates_[entry.first*n_ + c], c, factors_[entry.first]);
    }
    impact_[c] = value;
    photo_rhs_[c] = gas_[c] ? photo_yield_*volume_[c]*value : 0.;
    if (gas_[c]) {
      if (!(std::isfinite(value) && value >= 0.)) bad |= 1;
      if (value != 0.) any |= 1;
    }
  }
  if (bad) fail(SN_SOLVER, "invalid impact ionization source for photoionization");
  if (!any) {
    std::fill(photo_rate_.begin(), photo_rate_.end(), 0.);
    return;
  }
  for (int k = 0; k < 3; ++k) {
    int iterations = 0;
    double residual = 0.;
    const int status = photo_[k]->solve(photo_rhs_.data(), photo_solution_[k].data(), photo_tolerance_, 2000,
                                        &iterations, &residual);
    photo_iterations_ += iterations;
    if (status != SN_OK) {
      char buffer[96];
      std::snprintf(buffer, sizeof buffer, "%.3e after %d iterations (tolerance %.1e)", residual, iterations,
                    photo_tolerance_);
      fail(SN_SOLVER, std::string("Helmholtz photoionization multigrid did not converge: ") + buffer);
    }
  }
  double largest = 0.;
  int nonfinite = 0;
#pragma omp parallel
  {
    double local = 0.;
#pragma omp for reduction(|: nonfinite) schedule(static)
    for (index_t c = 0; c < n_; ++c) {
      double value = 0.;
      if (gas_[c]) {
        for (int k = 0; k < 3; ++k) value += photo_weight3_[k]*photo_solution_[k][c];
      }
      photo_rate_[c] = value;
      if (!std::isfinite(value)) nonfinite |= 1;
      local = std::max(local, value);
    }
#pragma omp critical(sn_engine_photo)
    largest = std::max(largest, local);
  }
  if (nonfinite) fail(SN_SOLVER, "invalid Helmholtz photoionization solution");
  // 反復解の許容誤差程度の負値は 0 に揃える（直接法の解は非負）。
  int negative = 0;
#pragma omp parallel for reduction(|: negative) schedule(static)
  for (index_t c = 0; c < n_; ++c) {
    if (photo_rate_[c] < 0.) {
      if (photo_rate_[c] < -1e-8*largest) negative |= 1;
      photo_rate_[c] = 0.;
    }
  }
  if (negative) fail(SN_SOLVER, "invalid Helmholtz photoionization solution");
}

void Engine::prepare_transport() {
  int bad = 0, invalid = 0;
#pragma omp parallel for reduction(|: bad) schedule(static)
  for (index_t f = 0; f < nf_; ++f) {
    if (!std::isfinite(face_velocity_[f])) bad |= 1;
  }
  if (bad) fail(SN_NONFINITE, "nonfinite transport velocity");
#pragma omp parallel for reduction(|: invalid) schedule(static)
  for (index_t c = 0; c < n_; ++c) {
    const double value = gas_[c] ? de_[c] : 0.;
    coefficient_[c] = value;
    if (!std::isfinite(value) || value < 0.) invalid |= 1;
  }
  if (invalid) fail(SN_INVALID, "diffusion coefficients must be finite and nonnegative");
  if (avalanche_) avalanche_gain();
  double transport_max = 0., diffusion_max = 0.;
  const int status = sn_transport_prepare(
      nr_, nz_, nf_, face_velocity_.data(), coefficient_.data(), gas_,
      radial_ids_.data(), axial_ids_.data(), low_, high_, low_gas_, high_gas_, interior_,
      coefficient_area_, volume_, distance_, gain_.data(),
      advection_.data(), diffusion_.data(), absorption_.data(), &transport_max, &diffusion_max);
  if (status != SN_OK) fail(status, "nonfinite transport face coefficients");
  // 法線勾配0の平板面: 流束 = 面の速度 × 気体側セルの密度（流入も許す）、拡散流束は0。
  for (index_t f : plate_faces_) {
    const double outward = low_gas_[f] ? face_velocity_[f] : -face_velocity_[f];
    absorption_[f] = coefficient_area_[f]*outward;
  }
  transport_limit_ = transport_max > 0. ? 1./transport_max : INF;
  diffusion_limit_ = diffusion_max > 0. ? 1./diffusion_max : INF;
  // イオンのドリフト（_prepare_ions）
  ion_flows_.assign(ns_, {});
  double maximum = 0.;
  for (index_t s : moving_ions_) {
    const double mobility = ion_mobility_[s];
    std::vector<double>& flow = ion_flows_[s];
    flow.assign(nf_, 0.);
    for (index_t f = 0; f < nf_; ++f) {
      const bool lg = low_gas_[f] != 0, hg = high_gas_[f] != 0;
      const double field = face_field_[f]*ion_field_scale_;
      if (!std::isfinite(field)) fail(SN_NONFINITE, "nonfinite face field for ion drift");
      double value = mobility*field*area_[f]*((lg || hg) ? 1. : 0.);
      if (lg != hg && !plate_neumann_[f] && ((lg && value < 0.) || (hg && value > 0.))) value = 0.;
      flow[f] = value;
    }
    std::vector<double> outflow(n_, 0.);
    for (index_t f = 0; f < nf_; ++f) {
      if (low_[f] >= 0) outflow[low_[f]] += std::max(flow[f], 0.);
      if (high_[f] >= 0) outflow[high_[f]] += std::max(-flow[f], 0.);
    }
    for (index_t c = 0; c < n_; ++c) {
      if (gas_[c]) maximum = std::max(maximum, outflow[c]/volume_[c]);
    }
  }
  ion_limit_ = maximum > 0. ? 1./maximum : INF;
  transport_limit_ = std::min(transport_limit_, ion_limit_);
}

void Engine::avalanche_gain() {
  // g(x) = x/(1-e^{-x})、x = ν·Δ/v（電子が流出する吸収面だけ）。x < -50 は -50 に揃える。
  const index_t m = static_cast<index_t>(absorbing_.size());
  int bad = 0;
#pragma omp parallel for reduction(|: bad) schedule(static)
  for (index_t k = 0; k < m; ++k) {
    const index_t f = absorbing_[k];
    const double outward = absorbing_sign_[k]*face_velocity_[f];
    double value = 1.;
    if (outward > 0.) {
      const index_t c = absorbing_donor_[k];
      double frequency = 0.;
      for (const ElectronTerm& term : electron_terms_) {
        frequency = frequency + static_cast<double>(term.nu)*mass_action(rates_[term.reaction*n_ + c], c, term.factors);
      }
      double x = std::max(frequency*absorbing_width_[k]/outward, -50.);
      value = std::fabs(x) < 1e-8 ? 1. + .5*x : x/(-std::expm1(-x));
    }
    if (!std::isfinite(value)) bad |= 1;
    gain_[f] = value;
  }
  if (bad) fail(SN_NONFINITE, "nonfinite avalanche boundary gain");
}

double Engine::maximum_face_mobility() const {
  double maximum_mobility = 0.;
#pragma omp parallel
  {
    double local = 0.;
#pragma omp for schedule(static)
    for (index_t f = 0; f < nf_; ++f) local = std::max(local, face_mobility_[f]);
#pragma omp critical(sn_engine_dielectric)
    maximum_mobility = std::max(maximum_mobility, local);
  }
  return maximum_mobility;
}

// 面の Σ|q|μn（Python の electrostatics.face_conduction）。移動度 0 の面には最大移動度を使い、
// 電極に接する面の電子も数える。
double Engine::conduction_at(index_t f, double maximum_mobility) const {
  const double* ne = densities_.data();
  const index_t lo = low_[f], hi = high_[f];
  double value = 0.;
  if (area_[f] != 0.) {
    const double left = lo >= 0 && gas_[lo] ? ne[lo] : 0.;
    const double right = hi >= 0 && gas_[hi] ? ne[hi] : 0.;
    const double mobility = face_mobility_[f];
    value = (mobility > 0. ? mobility : maximum_mobility)*std::max(left, right);
  }
  for (index_t s : moving_ions_) {
    const double left = lo >= 0 ? densities_[s*n_ + lo] : 0.;
    const double right = hi >= 0 ? densities_[s*n_ + hi] : 0.;
    value += std::abs(static_cast<double>(charges_[s]))*std::abs(ion_mobility_[s])*std::max(left, right);
  }
  return value;
}

double Engine::dielectric_limit() const {
  const double maximum_mobility = maximum_face_mobility();
  double maximum = 0.;
#pragma omp parallel
  {
    double local = 0.;
#pragma omp for schedule(static)
    for (index_t f = 0; f < nf_; ++f) local = std::max(local, conduction_at(f, maximum_mobility));
#pragma omp critical(sn_engine_dielectric)
    maximum = std::max(maximum, local);
  }
  maximum *= e_over_eps_;
  return maximum > 0. ? 1./maximum : INF;
}

double Engine::maximum_frequency() const {
  // 種ごとの損失頻度の最大値の最大値 = 全セル・全種の最大値。1 回の走査でまとめて求める。
  double maximum = -INF;
#pragma omp parallel
  {
    double local = -INF;
#pragma omp for schedule(static)
    for (index_t c = 0; c < n_; ++c) {
      if (!gas_[c]) continue;
      for (const std::vector<LossTerm>& terms : loss_terms_) {
        double sum = 0.;
        for (const LossTerm& term : terms) {
          const double rate = rates_[term.reaction*n_ + c];
          sum = sum + mass_action(term.nu == 1 ? rate : static_cast<double>(term.nu)*rate, c, term.factors);
        }
        local = std::max(local, sum);
      }
    }
#pragma omp critical(sn_engine_frequency)
    maximum = std::max(maximum, local);
  }
  return maximum;
}

double Engine::chemistry_limit() const {
  double maximum = maximum_frequency();
  if (!photo_.empty()) {
    double photo = -INF;
    int any = 0, depleted = 0;
    const double* oxygen = densities_.data() + i_o2_*n_;
#pragma omp parallel
    {
      double local = -INF;
#pragma omp for reduction(|: any, depleted) schedule(static)
      for (index_t c = 0; c < n_; ++c) {
        const double rate = photo_rate_[c];
        if (!(rate > 0.)) continue;
        any |= 1;
        if (oxygen[c] <= 0.) {
          depleted |= 1;
          continue;
        }
        local = std::max(local, rate/oxygen[c]);
      }
#pragma omp critical(sn_engine_chemistry)
      photo = std::max(photo, local);
    }
    if (depleted) return 0.;
    if (any) maximum += photo;
  }
  return maximum > 0. ? chemistry_fraction_/maximum : INF;
}

void Engine::prepare(double time, double voltage, double implicit_dt, double* out) {
  double t = now(), t1;
  auto lap = [&](int k) { t1 = now(); timers[k] += t1 - t; t = t1; };
  validate_densities();
  charge_density();
  lap(0);
  if (semi_implicit_ && implicit_dt > 0.) {
    if (!std::isfinite(implicit_dt)) fail(SN_SOLVER, "nonfinite semi-implicit time step");
    build_semi_implicit(voltage, implicit_dt);
    lap(15);
  }
  solve_poisson(time, voltage);
  lap(1);
  electric_field(voltage);
  lap(2);
  transport_coefficients();
  lap(3);
  reaction_coefficients();
  lap(4);
  photoionization();
  lap(5);
  int bad = 0;
  for (const std::vector<double>* v : {&rho_, &phi_, &ex_, &ey_, &abs_e_}) {
    const double* x = v->data();
#pragma omp parallel for reduction(|: bad) schedule(static)
    for (index_t c = 0; c < n_; ++c) {
      if (!std::isfinite(x[c])) bad |= 1;
    }
  }
  if (bad) fail(SN_REJECT, "nonfinite prepared field");
  prepare_transport();
  lap(6);
  out[0] = transport_limit_;
  out[1] = dielectric_limit();
  lap(7);
  out[2] = chemistry_limit();
  lap(8);
  out[3] = diffusion_limit_;
  out[4] = poisson_iterations_;
  out[5] = photo_iterations_;
}

void Engine::apply_reactions(double dt, int& bad) {
  // apply_reactions: 反応進行度 → 種ごとの増分 → 光電離・背景電離。セルごとに独立。
  const index_t R = nreact_, NS = ns_;
  const double background_scale = background_*(dt/config_dt_);
  int local_bad = 0;
#pragma omp parallel reduction(|: local_bad)
  {
    std::vector<double> extents(R), increments(NS);
#pragma omp for schedule(static)
    for (index_t c = 0; c < n_; ++c) {
      for (index_t r = 0; r < R; ++r) extents[r] = mass_action(dt*rates_[r*n_ + c], c, factors_[r]);
      for (index_t s = 0; s < NS; ++s) {
        double sum = 0.;
        for (const auto& term : changes_[s]) {
          sum = sum + (term.second == 1 ? extents[term.first] : static_cast<double>(term.second)*extents[term.first]);
        }
        increments[s] = sum;
      }
      const double mask = reaction_mask_[c] ? 1. : 0.;
      const double background = background_scale*mask;
      const double photo = dt*photo_rate_[c]*mask;
      for (index_t s = 0; s < NS; ++s) {
        double& d = densities_[s*n_ + c];
        if (s == 0) {
          d = d + ((increments[0] + photo) + background);
        } else if (s == i_o2_) {
          d += increments[s] - photo;
        } else if (s == i_o2p_) {
          d += (increments[s] + photo) + f_o2_*background;
        } else if (s == i_n2p_) {
          d += increments[s] + f_n2_*background;
        } else {
          d += increments[s];
        }
        if (!std::isfinite(d)) local_bad |= 1;
      }
    }
  }
  bad = local_bad;
}

bool Engine::try_step(double dt, std::string& reason) {
  step_start_ = now();
  if (dt > transport_limit_*(1. + 1e-12)) {
    reason = "explicit drift-diffusion constraint";
    return false;
  }
  double* ne = densities_.data();
  double losses[3];
  const int status = sn_transport_update(
      nr_, nz_, nf_, n_axial_, ne, gas_, centered_, radial_ids_.data(), axial_ids_.data(),
      low_, high_, low_gas_, interior_, area_, volume_,
      advection_.data(), diffusion_.data(), absorption_.data(),
      boundary_kind_, boundary_sources_, dr_, dz_, rh_, dt, transport_tmp_.data(), losses);
  if (status != SN_OK) {
    reason = "nonfinite transport solution or boundary loss";
    return false;
  }
  // イオンのドリフト（古い密度から計算してから電子と一緒に書き込む）
  std::vector<std::pair<index_t, std::vector<double>>> ions;
  for (index_t s : moving_ions_) {
    const std::vector<double>& flow = ion_flows_[s];
    const double* d = densities_.data() + s*n_;
    std::vector<double> net(n_, 0.);
    for (index_t f = 0; f < nf_; ++f) {
      const index_t lo = low_[f], hi = high_[f];
      double left = lo >= 0 ? d[lo] : 0., right = hi >= 0 ? d[hi] : 0.;
      if (plate_neumann_[f]) {  // 外側の密度 = 気体側セルの密度
        if (!low_gas_[f]) left = right;
        if (!high_gas_[f]) right = left;
      }
      const double flux = flow[f]*(flow[f] > 0. ? left : right);
      if (lo >= 0) net[lo] += -flux;
      if (hi >= 0) net[hi] += flux;
    }
    std::vector<double> updated(n_);
    for (index_t c = 0; c < n_; ++c) {
      updated[c] = (d[c] + dt*net[c]/volume_[c])*(gas_[c] ? 1. : 0.);
      if (!std::isfinite(updated[c])) {
        reason = "nonfinite ion drift solution";
        return false;
      }
    }
    ions.emplace_back(s, std::move(updated));
  }
  timers[9] += now() - step_start_;
  {
    const double* from = transport_tmp_.data();
#pragma omp parallel for schedule(static)
    for (index_t c = 0; c < n_; ++c) ne[c] = from[c];
  }
  for (auto& entry : ions) std::copy(entry.second.begin(), entry.second.end(), densities_.begin() + entry.first*n_);
  try {
    validate_densities();
  } catch (const Failure& failure) {
    reason = failure.message;
    return false;
  }
  double t_mark = now();
  timers[10] += t_mark - step_start_;
  if (dt > chemistry_limit()*(1. + 1e-12)) {
    reason = "chemistry constraint after transport";
    return false;
  }
  timers[11] += now() - t_mark;
  t_mark = now();
  int bad = 0;
  apply_reactions(dt, bad);
  if (bad) {
    reason = "nonfinite reaction update";
    return false;
  }
  try {
    validate_densities();
  } catch (const Failure& failure) {
    reason = failure.message;
    return false;
  }
  timers[12] += now() - t_mark;
  t_mark = now();
  if (!semi_implicit_ && dt > dielectric_limit()*(1. + 1e-12)) {
    reason = "dielectric constraint after reactions";
    return false;
  }
  timers[13] += now() - t_mark;
  for (int k = 0; k < 3; ++k) losses_[k] += losses[k];
  return true;
}

void Engine::advance(double dt, int max_retries, double dt_min, double* out) {
  const double t0 = now();
  copy_parallel(densities_, saved_);
  timers[14] += now() - t0;
  for (int retries = 0; retries <= max_retries; ++retries) {
    std::string reason;
    if (try_step(dt, reason)) {
      out[0] = dt;
      out[1] = retries;
      return;
    }
    copy_parallel(saved_, densities_);
    if (retries == max_retries || dt*.5 < dt_min) {
      char buffer[64];
      std::snprintf(buffer, sizeof buffer, "%.6e", dt);
      fail(SN_REJECT, std::string("step rejected at dt=") + buffer + ": " + reason);
    }
    dt *= .5;
  }
}

void Engine::diagnostics(double* out) const {
  const double two_pi = 2.*3.14159265358979323846;
  double min_ne = INF, max_ne = -INF, max_e = -INF, number = 0., charge = 0.;
  const double* ne = densities_.data();
#pragma omp parallel
  {
    double lmin = INF, lmax = -INF, le = -INF;
#pragma omp for reduction(+: number, charge) schedule(static)
    for (index_t c = 0; c < n_; ++c) {
      const double value = ne[c];
      if (gas_[c]) lmin = std::min(lmin, value);
      lmax = std::max(lmax, value);
      le = std::max(le, abs_e_[c]);
      const double volume = volume_[c]*two_pi;
      number += value*volume;
      double net = 0.;
      for (index_t s : charged_) net += static_cast<double>(charges_[s])*densities_[s*n_ + c];
      charge += charge_unit_*net*volume;
    }
#pragma omp critical(sn_engine_diagnostics)
    {
      min_ne = std::min(min_ne, lmin);
      max_ne = std::max(max_ne, lmax);
      max_e = std::max(max_e, le);
    }
  }
  out[0] = min_ne; out[1] = max_ne; out[2] = max_e; out[3] = number; out[4] = charge;
  out[5] = losses_[0]; out[6] = losses_[1]; out[7] = losses_[2];
}

const std::vector<double>& Engine::output(const std::string& name) const {
  if (name == "densities") return densities_;
  if (name == "phi") return phi_;
  if (name == "space_charge_potential") return space_charge_;
  if (name == "rho") return rho_;
  if (name == "ex") return ex_;
  if (name == "ey") return ey_;
  if (name == "abs_e") return abs_e_;
  if (name == "de") return de_;
  if (name == "photoionization") return photo_rate_;
  if (name == "face_field") return face_field_;
  if (name == "face_mobility") return face_mobility_;
  if (name == "face_velocity") return face_velocity_;
  if (name == "reaction_rates") return rates_;
  if (name == "timers") return timers;
  fail(SN_INVALID, "unknown output " + name);
}

}  // namespace sn

// ---- C ABI ----

namespace {

template <class Function>
int guarded(void* handle, Function&& function) {
  auto* engine = static_cast<sn::Engine*>(handle);
  try {
    function(*engine);
    return SN_OK;
  } catch (const sn::Failure& failure) {
    engine->message = failure.message;
    return failure.status;
  } catch (const std::exception& error) {
    engine->message = error.what();
    return SN_INVALID;
  }
}

}  // namespace

SN_API void* sn_engine_create() { return new sn::Engine(); }

SN_API void sn_engine_destroy(void* handle) { delete static_cast<sn::Engine*>(handle); }

SN_API const char* sn_engine_message(void* handle) {
  return static_cast<sn::Engine*>(handle)->message.c_str();
}

SN_API int sn_engine_set_scalar(void* handle, const char* name, double value) {
  return guarded(handle, [&](sn::Engine& e) { e.scalars[name] = value; });
}

// kind: 0 = float64, 1 = int64, 2 = uint8
SN_API int sn_engine_set_array(void* handle, const char* name, int kind, const void* data, index_t size) {
  return guarded(handle, [&](sn::Engine& e) {
    if (kind == 0) {
      const double* p = static_cast<const double*>(data);
      e.f64[name].assign(p, p + size);
    } else if (kind == 1) {
      const index_t* p = static_cast<const index_t*>(data);
      e.i64[name].assign(p, p + size);
    } else {
      const std::uint8_t* p = static_cast<const std::uint8_t*>(data);
      e.u8[name].assign(p, p + size);
    }
  });
}

SN_API int sn_engine_initialize(void* handle) {
  return guarded(handle, [&](sn::Engine& e) { e.initialize(); });
}

SN_API int sn_engine_load_densities(void* handle, const double* values) {
  return guarded(handle, [&](sn::Engine& e) { e.load_densities(values); });
}

SN_API int sn_engine_prepare(void* handle, double time, double voltage, double implicit_dt, double* out) {
  return guarded(handle, [&](sn::Engine& e) { e.prepare(time, voltage, implicit_dt, out); });
}

SN_API int sn_engine_advance(void* handle, double dt, int max_retries, double dt_min, double* out) {
  return guarded(handle, [&](sn::Engine& e) { e.advance(dt, max_retries, dt_min, out); });
}

SN_API int sn_engine_diagnostics(void* handle, double* out) {
  return guarded(handle, [&](sn::Engine& e) { e.diagnostics(out); });
}

SN_API int sn_engine_output_size(void* handle, const char* name, index_t* size) {
  return guarded(handle, [&](sn::Engine& e) { *size = static_cast<index_t>(e.output(name).size()); });
}

SN_API int sn_engine_output(void* handle, const char* name, double* out) {
  return guarded(handle, [&](sn::Engine& e) {
    const std::vector<double>& values = e.output(name);
    std::copy(values.begin(), values.end(), out);
  });
}
