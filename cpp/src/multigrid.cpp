#include "multigrid.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace sn {

namespace {

constexpr index_t COARSEST_CELLS = 256;

// 最大絶対値。非有限値が一つでもあれば NaN を返す（std::max は NaN を無視するので別に数える）。
double max_abs(const double* v, index_t n) {
  double result = 0.;
  int bad = 0;
#pragma omp parallel
  {
    double local = 0.;
#pragma omp for reduction(|: bad) schedule(static)
    for (index_t k = 0; k < n; ++k) {
      const double a = std::abs(v[k]);
      if (!std::isfinite(a)) bad |= 1;
      else if (a > local) local = a;
    }
#pragma omp critical(sn_mg_max)
    result = std::max(result, local);
  }
  return bad ? std::numeric_limits<double>::quiet_NaN() : result;
}

double dot(const double* a, const double* b, index_t n) {
  double sum = 0.;
#pragma omp parallel for reduction(+: sum) schedule(static)
  for (index_t k = 0; k < n; ++k) sum += a[k]*b[k];
  return sum;
}

template <class T>
std::vector<real> to_real(const std::vector<T>& values) {
  std::vector<real> out(values.size());
  for (std::size_t k = 0; k < values.size(); ++k) out[k] = static_cast<real>(values[k]);
  return out;
}

// 5 点行列の全対角（結合を足し込んだ値）。
std::vector<double> full_diagonal(index_t nr, index_t nz, const std::vector<double>& base,
                                  const std::vector<double>& cr, const std::vector<double>& cz) {
  std::vector<double> diag(base);
  for (index_t j = 0; j < nz; ++j) {
    for (index_t i = 0; i < nr; ++i) {
      const index_t c = i + nr*j;
      if (i > 0) diag[c] += cr[(i - 1) + (nr - 1)*j];
      if (i + 1 < nr) diag[c] += cr[i + (nr - 1)*j];
      if (j > 0) diag[c] += cz[i + nr*(j - 1)];
      if (j + 1 < nz) diag[c] += cz[i + nr*j];
    }
  }
  return diag;
}

}  // namespace

Multigrid::Multigrid(index_t nr, index_t nz, const double* cr, const double* cz,
                     const double* diagonal, const std::uint8_t* active,
                     const double* r_faces, const double* z_faces,
                     const double* boundary_r, const double* boundary_z,
                     bool rediscretize, bool bilinear)
    : nr_(nr), nz_(nz), rediscretize_(rediscretize), bilinear_(bilinear) {
  const index_t n = nr*nz;
  cr_.assign(cr, cr + (nr - 1)*nz);
  cz_.assign(cz, cz + nr*(nz - 1));
  diag_ = full_diagonal(nr, nz, std::vector<double>(diagonal, diagonal + n), cr_, cz_);

  levels_.emplace_back();
  {
    Level& fine = levels_.back();
    fine.nr = nr;
    fine.nz = nz;
    fine.active.assign(active, active + n);
    fine.diag64 = diag_;
    fine.cr64 = cr_;
    fine.cz64 = cz_;
    fine.r_faces.assign(r_faces, r_faces + nr + 1);
    fine.z_faces.assign(z_faces, z_faces + nz + 1);
    fine.rh.resize(nr);
    fine.zh.resize(nz);
    for (index_t i = 0; i < nr; ++i) fine.rh[i] = .5*(fine.r_faces[i] + fine.r_faces[i + 1]);
    for (index_t j = 0; j < nz; ++j) fine.zh[j] = .5*(fine.z_faces[j] + fine.z_faces[j + 1]);
    fine.boundary_r.assign(n, 0.);
    fine.boundary_z.assign(n, 0.);
    fine.volume_term.assign(n, 0.);
    for (index_t c = 0; c < n; ++c) {
      if (boundary_r) fine.boundary_r[c] = boundary_r[c];
      if (boundary_z) fine.boundary_z[c] = boundary_z[c];
      // 体積項は差し引きの残り。Poisson では丸め誤差だけが残るので 0 に揃える。
      double volume = diagonal[c] - fine.boundary_r[c] - fine.boundary_z[c];
      if (std::abs(volume) <= 1e-12*std::abs(diagonal[c])) volume = 0.;
      fine.volume_term[c] = std::max(volume, 0.);
    }
  }
  while (levels_.back().n() > COARSEST_CELLS && (levels_.back().nr > 1 || levels_.back().nz > 1)) {
    Level coarse;
    coarsen(levels_.back(), coarse);
    levels_.push_back(std::move(coarse));
  }
  for (Level& level : levels_) {
    level.diag = to_real(level.diag64);
    level.cr = to_real(level.cr64);
    level.cz = to_real(level.cz64);
    factor_lines(level);
    level.x.assign(level.n(), 0.f);
    level.b.assign(level.n(), 0.f);
    level.r.assign(level.n(), 0.f);
  }
  factor_coarsest();
  // 階層を作り終えたら、作成用の倍精度配列は捨てる（最粗レベルの分解も済んでいる）。
  for (Level& level : levels_) {
    for (std::vector<double>* v : {&level.diag64, &level.cr64, &level.cz64, &level.boundary_r,
                                   &level.boundary_z, &level.volume_term}) {
      std::vector<double>().swap(*v);
    }
  }
  for (std::vector<double>* v : {&r_, &z_, &p_, &q_, &r_old_, &best_}) v->assign(n, 0.);
}

void Multigrid::build_transfer(const std::vector<double>& fine_centers,
                               const std::vector<double>& coarse_centers, index_t factor,
                               bool bilinear, Transfer1D& T) {
  const index_t nf = static_cast<index_t>(fine_centers.size());
  const index_t nc = static_cast<index_t>(coarse_centers.size());
  T.own.assign(nf, 0);
  T.neighbor.assign(nf, -1);
  std::vector<double> weight(nf, 0.);
  for (index_t i = 0; i < nf; ++i) {
    const index_t I = i/factor;
    T.own[i] = I;
    if (!bilinear || factor == 1) continue;
    const double x = fine_centers[i], X = coarse_centers[I];
    if (x < X && I > 0) {
      T.neighbor[i] = I - 1;
      weight[i] = (X - x)/(X - coarse_centers[I - 1]);
    } else if (x > X && I + 1 < nc) {
      T.neighbor[i] = I + 1;
      weight[i] = (x - X)/(coarse_centers[I + 1] - X);
    }
  }
  T.weight = to_real(weight);
  // 粗格子の列ごとの受け取り表（CSR）
  std::vector<std::vector<std::pair<index_t, double>>> lists(nc);
  for (index_t i = 0; i < nf; ++i) {
    lists[T.own[i]].emplace_back(i, 1. - weight[i]);
    if (T.neighbor[i] >= 0) lists[T.neighbor[i]].emplace_back(i, weight[i]);
  }
  T.start.assign(nc + 1, 0);
  T.fine.clear();
  T.fine_weight.clear();
  for (index_t I = 0; I < nc; ++I) {
    for (const auto& entry : lists[I]) {
      T.fine.push_back(entry.first);
      T.fine_weight.push_back(static_cast<real>(entry.second));
    }
    T.start[I + 1] = static_cast<index_t>(T.fine.size());
  }
}

void Multigrid::coarsen(Level& fine, Level& coarse) const {
  const index_t fr = fine.nr > 1 ? 2 : 1, fz = fine.nz > 1 ? 2 : 1;
  const index_t nr = (fine.nr + fr - 1)/fr, nz = (fine.nz + fz - 1)/fz;
  coarse.nr = nr;
  coarse.nz = nz;
  // 幾何: 粗格子の面は細格子の fr（fz）枚おきの面。中心は面の中点（grid.py と同じ）。
  coarse.r_faces.resize(nr + 1);
  coarse.z_faces.resize(nz + 1);
  for (index_t I = 0; I <= nr; ++I) coarse.r_faces[I] = fine.r_faces[std::min(I*fr, fine.nr)];
  for (index_t J = 0; J <= nz; ++J) coarse.z_faces[J] = fine.z_faces[std::min(J*fz, fine.nz)];
  coarse.rh.resize(nr);
  coarse.zh.resize(nz);
  for (index_t I = 0; I < nr; ++I) coarse.rh[I] = .5*(coarse.r_faces[I] + coarse.r_faces[I + 1]);
  for (index_t J = 0; J < nz; ++J) coarse.zh[J] = .5*(coarse.z_faces[J] + coarse.z_faces[J + 1]);
  build_transfer(fine.rh, coarse.rh, fr, bilinear_, fine.to_coarse_r);
  build_transfer(fine.zh, coarse.zh, fz, bilinear_, fine.to_coarse_z);

  const index_t n = nr*nz;
  std::vector<double> base(n, 0.);
  coarse.active.assign(n, 0);
  coarse.boundary_r.assign(n, 0.);
  coarse.boundary_z.assign(n, 0.);
  coarse.volume_term.assign(n, 0.);
  coarse.cr64.assign((nr - 1)*nz, 0.);
  coarse.cz64.assign(nr*(nz - 1), 0.);
  for (index_t j = 0; j < fine.nz; ++j) {
    for (index_t i = 0; i < fine.nr; ++i) {
      const index_t c = i + fine.nr*j;
      if (!fine.active[c]) continue;
      const index_t I = i/fr, J = j/fz, C = I + nr*J;
      coarse.active[C] = 1;
      if (rediscretize_) {
        // 境界項 ~ 面積 / 半幅: 半幅の比（= 幅の比）で縮める。体積項はそのまま足す。
        const double sr = (fine.r_faces[i + 1] - fine.r_faces[i])/(coarse.r_faces[I + 1] - coarse.r_faces[I]);
        const double sz = (fine.z_faces[j + 1] - fine.z_faces[j])/(coarse.z_faces[J + 1] - coarse.z_faces[J]);
        coarse.boundary_r[C] += fine.boundary_r[c]*sr;
        coarse.boundary_z[C] += fine.boundary_z[c]*sz;
        coarse.volume_term[C] += fine.volume_term[c];
      } else {
        // Galerkin（区分定数の集約）: 全対角の和から内部結合の 2 倍を引く。
        base[C] += fine.diag64[c];
      }
    }
  }
  for (index_t j = 0; j < fine.nz; ++j) {
    for (index_t i = 0; i + 1 < fine.nr; ++i) {
      const double w = fine.cr64[i + (fine.nr - 1)*j];
      if (w == 0.) continue;
      const index_t I = i/fr, I2 = (i + 1)/fr, J = j/fz;
      if (I == I2) {
        if (!rediscretize_) base[I + nr*J] -= 2.*w;
      } else {
        const double ratio = rediscretize_
            ? (fine.rh[i + 1] - fine.rh[i])/(coarse.rh[I2] - coarse.rh[I]) : 1.;
        coarse.cr64[I + (nr - 1)*J] += w*ratio;
      }
    }
  }
  for (index_t j = 0; j + 1 < fine.nz; ++j) {
    for (index_t i = 0; i < fine.nr; ++i) {
      const double w = fine.cz64[i + fine.nr*j];
      if (w == 0.) continue;
      const index_t I = i/fr, J = j/fz, J2 = (j + 1)/fz;
      if (J == J2) {
        if (!rediscretize_) base[I + nr*J] -= 2.*w;
      } else {
        const double ratio = rediscretize_
            ? (fine.zh[j + 1] - fine.zh[j])/(coarse.zh[J2] - coarse.zh[J]) : 1.;
        coarse.cz64[I + nr*J] += w*ratio;
      }
    }
  }
  if (rediscretize_) {
    for (index_t C = 0; C < n; ++C) {
      base[C] = coarse.boundary_r[C] + coarse.boundary_z[C] + coarse.volume_term[C];
    }
    coarse.diag64 = full_diagonal(nr, nz, base, coarse.cr64, coarse.cz64);
  } else {
    coarse.diag64 = base;  // Galerkin では base がすでに全対角
  }
  for (index_t C = 0; C < n; ++C) {
    if (!coarse.active[C] || !(coarse.diag64[C] > 0.)) coarse.diag64[C] = 1.;
  }
}

void Multigrid::factor_lines(Level& L) {
  const index_t nr = L.nr, nz = L.nz, n = L.n();
  std::vector<double> z_g(n), z_inv(n), r_g(n), r_inv(n);
  for (index_t i = 0; i < nr; ++i) {
    for (index_t j = 0; j < nz; ++j) {
      const index_t c = i + nr*j;
      const double upper = j + 1 < nz ? L.cz64[c] : 0.;
      const double denominator = j == 0 ? L.diag64[c] : L.diag64[c] - L.cz64[c - nr]*z_g[c - nr];
      z_inv[c] = 1./denominator;
      z_g[c] = upper*z_inv[c];
    }
  }
  for (index_t j = 0; j < nz; ++j) {
    for (index_t i = 0; i < nr; ++i) {
      const index_t c = i + nr*j;
      const double upper = i + 1 < nr ? L.cr64[i + (nr - 1)*j] : 0.;
      const double denominator = i == 0 ? L.diag64[c] : L.diag64[c] - L.cr64[(i - 1) + (nr - 1)*j]*r_g[c - 1];
      r_inv[c] = 1./denominator;
      r_g[c] = upper*r_inv[c];
    }
  }
  L.z_g = to_real(z_g);
  L.z_inv = to_real(z_inv);
  L.r_g = to_real(r_g);
  L.r_inv = to_real(r_inv);
}

void Multigrid::apply(const double* x, double* y) const {
  const index_t nr = nr_, nz = nz_;
  const double* diag = diag_.data();
  const double* cr = cr_.data();
  const double* cz = cz_.data();
#pragma omp parallel for schedule(static)
  for (index_t j = 0; j < nz; ++j) {
    for (index_t i = 0; i < nr; ++i) {
      const index_t c = i + nr*j;
      double value = diag[c]*x[c];
      if (i > 0) value -= cr[(i - 1) + (nr - 1)*j]*x[c - 1];
      if (i + 1 < nr) value -= cr[i + (nr - 1)*j]*x[c + 1];
      if (j > 0) value -= cz[c - nr]*x[c - nr];
      if (j + 1 < nz) value -= cz[c]*x[c + nr];
      y[c] = value;
    }
  }
}

void Multigrid::residual(Level& L) {
  const index_t nr = L.nr, nz = L.nz;
  const real* diag = L.diag.data();
  const real* cr = L.cr.data();
  const real* cz = L.cz.data();
  const real* x = L.x.data();
  const real* b = L.b.data();
  real* r = L.r.data();
#pragma omp parallel for schedule(static)
  for (index_t j = 0; j < nz; ++j) {
    for (index_t i = 0; i < nr; ++i) {
      const index_t c = i + nr*j;
      real value = b[c] - diag[c]*x[c];
      if (i > 0) value += cr[(i - 1) + (nr - 1)*j]*x[c - 1];
      if (i + 1 < nr) value += cr[i + (nr - 1)*j]*x[c + 1];
      if (j > 0) value += cz[c - nr]*x[c - nr];
      if (j + 1 < nz) value += cz[c]*x[c + nr];
      r[c] = value;
    }
  }
}

void Multigrid::smooth_z_lines(Level& L, int color) {
  // 同じ色の列（i = color, color+2, ...）の三重対角系を、行 j ごとにまとめて掃く Thomas 法。
  // 列ごとに解くとメモリをストライド nr で辿ってキャッシュを外すので、各スレッドが列の範囲を
  // 受け持ち、j を進めながら行内の要素を処理する。消去係数は factor_lines で前計算してある。
  const index_t nr = L.nr, nz = L.nz;
  real* x = L.x.data();
  const real* b = L.b.data();
  const real* cr = L.cr.data();
  const real* cz = L.cz.data();
  const real* g = L.z_g.data();
  const real* inv = L.z_inv.data();
  const index_t columns = (nr - color + 1)/2;
#pragma omp parallel
  {
#ifdef _OPENMP
    const index_t threads = omp_get_num_threads(), thread = omp_get_thread_num();
#else
    const index_t threads = 1, thread = 0;
#endif
    const index_t k0 = columns*thread/threads, k1 = columns*(thread + 1)/threads;
    for (index_t j = 0; j < nz; ++j) {
      const index_t row = nr*j;
      const real* crow = cr + (nr - 1)*j;
      for (index_t k = k0; k < k1; ++k) {
        const index_t i = color + 2*k, c = i + row;
        real rhs = b[c];
        if (i > 0) rhs += crow[i - 1]*x[c - 1];
        if (i + 1 < nr) rhs += crow[i]*x[c + 1];
        if (j > 0) rhs += cz[c - nr]*x[c - nr];
        x[c] = rhs*inv[c];
      }
    }
    for (index_t j = nz - 2; j >= 0; --j) {
      const index_t row = nr*j;
      for (index_t k = k0; k < k1; ++k) {
        const index_t c = color + 2*k + row;
        x[c] += g[c]*x[c + nr];
      }
    }
  }
}

void Multigrid::smooth_r_lines(Level& L, int color) {
  // 同じ色の行（j = color, color+2, ...）の r 方向三重対角系。行は連続なので行ごとに解く。
  const index_t nr = L.nr, nz = L.nz;
  real* x = L.x.data();
  const real* b = L.b.data();
  const real* cr = L.cr.data();
  const real* cz = L.cz.data();
  const real* g = L.r_g.data();
  const real* inv = L.r_inv.data();
  const index_t rows = (nz - color + 1)/2;
#pragma omp parallel for schedule(static)
  for (index_t k = 0; k < rows; ++k) {
    const index_t j = color + 2*k, row = nr*j;
    const real* crow = cr + (nr - 1)*j;
    real* xr = x + row;
    const real* br = b + row;
    const real* gr = g + row;
    const real* ir = inv + row;
    const real* below = j > 0 ? x + row - nr : nullptr;
    const real* above = j + 1 < nz ? x + row + nr : nullptr;
    const real* cbelow = j > 0 ? cz + row - nr : nullptr;
    const real* cabove = j + 1 < nz ? cz + row : nullptr;
    real previous = 0.f;
    for (index_t i = 0; i < nr; ++i) {
      real rhs = br[i];
      if (below) rhs += cbelow[i]*below[i];
      if (above) rhs += cabove[i]*above[i];
      if (i > 0) rhs += crow[i - 1]*previous;
      previous = rhs*ir[i];
      xr[i] = previous;
    }
    for (index_t i = nr - 2; i >= 0; --i) xr[i] += gr[i]*xr[i + 1];
  }
}

void Multigrid::smooth_points(Level& L, int color) {
  const index_t nr = L.nr, nz = L.nz;
  real* x = L.x.data();
  const real* b = L.b.data();
  const real* cr = L.cr.data();
  const real* cz = L.cz.data();
  const real* diag = L.diag.data();
#pragma omp parallel for schedule(static)
  for (index_t j = 0; j < nz; ++j) {
    for (index_t i = (j + color) & 1; i < nr; i += 2) {
      const index_t c = i + nr*j;
      real value = b[c];
      if (i > 0) value += cr[(i - 1) + (nr - 1)*j]*x[c - 1];
      if (i + 1 < nr) value += cr[i + (nr - 1)*j]*x[c + 1];
      if (j > 0) value += cz[c - nr]*x[c - nr];
      if (j + 1 < nz) value += cz[c]*x[c + nr];
      x[c] = value/diag[c];
    }
  }
}

void Multigrid::smooth(Level& L, bool reverse) const {
  if (smoother == 2) {
    smooth_points(L, reverse ? 1 : 0);
    smooth_points(L, reverse ? 0 : 1);
    return;
  }
  if (!reverse) {
    smooth_z_lines(L, 0);
    smooth_z_lines(L, 1);
    if (smoother == 0) {
      smooth_r_lines(L, 0);
      smooth_r_lines(L, 1);
    }
  } else {
    if (smoother == 0) {
      smooth_r_lines(L, 1);
      smooth_r_lines(L, 0);
    }
    smooth_z_lines(L, 1);
    smooth_z_lines(L, 0);
  }
}

void Multigrid::restrict_residual(const Level& L, Level& C) {
  const Transfer1D& tr = L.to_coarse_r;
  const Transfer1D& tz = L.to_coarse_z;
#pragma omp parallel for schedule(static)
  for (index_t J = 0; J < C.nz; ++J) {
    real* out = C.b.data() + C.nr*J;
    for (index_t I = 0; I < C.nr; ++I) out[I] = 0.f;
    for (index_t q = tz.start[J]; q < tz.start[J + 1]; ++q) {
      const index_t row = L.nr*tz.fine[q];
      const real wz = tz.fine_weight[q];
      for (index_t I = 0; I < C.nr; ++I) {
        real sum = 0.f;
        for (index_t p = tr.start[I]; p < tr.start[I + 1]; ++p) {
          const index_t c = tr.fine[p] + row;
          if (L.active[c]) sum += tr.fine_weight[p]*L.r[c];
        }
        out[I] += wz*sum;
      }
    }
  }
}

void Multigrid::prolongate(const Level& C, Level& L) {
  const Transfer1D& tr = L.to_coarse_r;
  const Transfer1D& tz = L.to_coarse_z;
  const real* e = C.x.data();
#pragma omp parallel for schedule(static)
  for (index_t j = 0; j < L.nz; ++j) {
    const index_t J0 = tz.own[j], J1 = tz.neighbor[j];
    const real wz1 = tz.weight[j], wz0 = 1.f - wz1;
    const real* e0 = e + C.nr*J0;
    const real* e1 = J1 >= 0 ? e + C.nr*J1 : e0;
    for (index_t i = 0; i < L.nr; ++i) {
      const index_t c = i + L.nr*j;
      if (!L.active[c]) continue;
      const index_t I0 = tr.own[i], I1 = tr.neighbor[i];
      const real wr1 = tr.weight[i], wr0 = 1.f - wr1;
      real value = wr0*(wz0*e0[I0] + wz1*e1[I0]);
      if (I1 >= 0) value += wr1*(wz0*e0[I1] + wz1*e1[I1]);
      L.x[c] += value;
    }
  }
}

void Multigrid::vcycle(std::size_t depth) {
  Level& L = levels_[depth];
  if (depth + 1 == levels_.size()) {
    solve_coarsest(L);
    return;
  }
  std::fill(L.x.begin(), L.x.end(), 0.f);
  for (int s = 0; s < pre_sweeps; ++s) smooth(L, false);
  residual(L);
  Level& C = levels_[depth + 1];
  restrict_residual(L, C);
  vcycle(depth + 1);
  prolongate(C, L);
  for (int s = 0; s < post_sweeps; ++s) smooth(L, true);
}

void Multigrid::factor_coarsest() {
  const Level& L = levels_.back();
  const index_t n = L.n();
  std::vector<double>& a = coarse_factor_;
  a.assign(n*n, 0.);
  for (index_t j = 0; j < L.nz; ++j) {
    for (index_t i = 0; i < L.nr; ++i) {
      const index_t c = i + L.nr*j;
      a[c*n + c] = L.diag64[c];
      if (i + 1 < L.nr) {
        const double w = L.cr64[i + (L.nr - 1)*j];
        a[c*n + c + 1] = a[(c + 1)*n + c] = -w;
      }
      if (j + 1 < L.nz) {
        const double w = L.cz64[i + L.nr*j];
        a[c*n + c + L.nr] = a[(c + L.nr)*n + c] = -w;
      }
    }
  }
  for (index_t k = 0; k < n; ++k) {
    double d = a[k*n + k];
    for (index_t m = 0; m < k; ++m) d -= a[k*n + m]*a[k*n + m];
    d = std::sqrt(std::max(d, 1e-300));
    a[k*n + k] = d;
    for (index_t row = k + 1; row < n; ++row) {
      double v = a[row*n + k];
      for (index_t m = 0; m < k; ++m) v -= a[row*n + m]*a[k*n + m];
      a[row*n + k] = v/d;
    }
  }
}

void Multigrid::solve_coarsest(Level& L) const {
  const index_t n = L.n();
  const std::vector<double>& a = coarse_factor_;
  std::vector<double> y(n);
  for (index_t k = 0; k < n; ++k) {
    double v = L.b[k];
    for (index_t m = 0; m < k; ++m) v -= a[k*n + m]*y[m];
    y[k] = v/a[k*n + k];
  }
  for (index_t k = n - 1; k >= 0; --k) {
    double v = y[k];
    for (index_t m = k + 1; m < n; ++m) v -= a[m*n + k]*y[m];
    y[k] = v/a[k*n + k];
  }
  for (index_t k = 0; k < n; ++k) L.x[k] = static_cast<real>(y[k]);
}

int Multigrid::solve(const double* b, double* x, double tolerance, int max_iterations,
                     int* iterations, double* relative_residual) {
  const index_t n = size();
  const double scale = max_abs(b, n);
  *iterations = 0;
  if (scale == 0.) {
    std::fill(x, x + n, 0.);
    *relative_residual = 0.;
    return SN_OK;
  }
  Level& fine = levels_[0];
  double* r = r_.data();
  double* z = z_.data();
  double* p = p_.data();
  double* q = q_.data();
  double* r_old = r_old_.data();
  auto true_residual = [&]() {
    apply(x, r);
#pragma omp parallel for schedule(static)
    for (index_t k = 0; k < n; ++k) r[k] = b[k] - r[k];
    return max_abs(r, n)/scale;
  };
  // 単精度の V サイクルが残差の大きさ（桁）に左右されないよう、最大値で正規化して渡す。
  auto precondition = [&]() {
    const double norm = max_abs(r, n);
    const double inverse = norm > 0. ? 1./norm : 1.;
    real* fb = fine.b.data();
#pragma omp parallel for schedule(static)
    for (index_t k = 0; k < n; ++k) fb[k] = static_cast<real>(r[k]*inverse);
    vcycle(0);
    const real* fx = fine.x.data();
#pragma omp parallel for schedule(static)
    for (index_t k = 0; k < n; ++k) z[k] = static_cast<double>(fx[k])*norm;
  };
  double residual = true_residual();
  if (!std::isfinite(residual)) return SN_NONFINITE;
  if (residual <= tolerance) {
    *relative_residual = residual;
    return SN_OK;
  }
  // 単精度の前処理は厳密には線形・対称でないので、Polak-Ribière 型の柔軟 CG を使う。
  // 許容値が倍精度の丸め誤差の下限に近いと、漸化式が崩れて残差が増え始めることがある。
  // 最良の解を保持し、破綻（非有限・pq <= 0）、増大（最良の DIVERGE 倍）、停滞（STALL 回改善なし）で
  // 最良の解から真の残差で出直す（最大 MAX_RESTARTS 回）。
  // CG は残差の最大値を単調に減らすとは限らず、局在した右辺（光電離の源など）では最初の数回で
  // 一時的に 10 倍以上になることがある。発散の判定はそれより十分大きい倍率にする。
  constexpr double DIVERGE = 1e4;
  constexpr int STALL = 20, MAX_RESTARTS = 3;
  double* best = best_.data();
  std::copy(x, x + n, best);
  double best_residual = residual;
  int since_best = 0, restarts = 0;
  precondition();
  std::copy(z, z + n, p);
  double rz = dot(r, z, n);
  for (int k = 1; k <= max_iterations; ++k) {
    *iterations = k;
    apply(p, q);
    const double pq = dot(p, q, n);
    const double alpha = rz/pq;
    bool broken = !(std::isfinite(alpha) && pq > 0.);
    if (!broken) {
#pragma omp parallel for schedule(static)
      for (index_t m = 0; m < n; ++m) {
        x[m] += alpha*p[m];
        r_old[m] = r[m];
        r[m] -= alpha*q[m];
      }
      residual = max_abs(r, n)/scale;
      broken = !std::isfinite(residual);
    }
    if (!broken) {
      if (residual <= tolerance) {
        residual = true_residual();  // 漸化式の残差のずれを確かめる
        if (residual <= tolerance) {
          *relative_residual = residual;
          return SN_OK;
        }
      }
      if (residual < best_residual) {
        best_residual = residual;
        std::copy(x, x + n, best);
        since_best = 0;
      } else {
        ++since_best;
      }
    }
    if (broken || residual > DIVERGE*best_residual || since_best >= STALL) {
      if (restarts == MAX_RESTARTS) break;
      ++restarts;
      std::copy(best, best + n, x);
      residual = true_residual();
      best_residual = residual;
      since_best = 0;
      precondition();
      std::copy(z, z + n, p);
      rz = dot(r, z, n);
      continue;
    }
    precondition();
    double rz_new = 0., overlap = 0.;
#pragma omp parallel for reduction(+: rz_new, overlap) schedule(static)
    for (index_t m = 0; m < n; ++m) {
      rz_new += r[m]*z[m];
      overlap += r_old[m]*z[m];
    }
    const double beta = (rz_new - overlap)/rz;
    rz = rz_new;
#pragma omp parallel for schedule(static)
    for (index_t m = 0; m < n; ++m) p[m] = z[m] + beta*p[m];
  }
  std::copy(best, best + n, x);
  *relative_residual = true_residual();
  return *relative_residual <= tolerance ? SN_OK : SN_SOLVER;
}

}  // namespace sn

// ---- C ABI ----

SN_API void* sn_mg_create(index_t nr, index_t nz, const double* cr, const double* cz,
                          const double* diagonal, const std::uint8_t* active,
                          const double* r_faces, const double* z_faces,
                          const double* boundary_r, const double* boundary_z,
                          int rediscretize, int bilinear) {
  try {
    return new sn::Multigrid(nr, nz, cr, cz, diagonal, active, r_faces, z_faces,
                             boundary_r, boundary_z, rediscretize != 0, bilinear != 0);
  } catch (...) {
    return nullptr;
  }
}

SN_API void sn_mg_destroy(void* handle) { delete static_cast<sn::Multigrid*>(handle); }

// 平滑化の回数と種類を設定し、レベル数を返す。
SN_API int sn_mg_configure(void* handle, int pre_sweeps, int post_sweeps, int smoother) {
  auto* mg = static_cast<sn::Multigrid*>(handle);
  mg->pre_sweeps = pre_sweeps;
  mg->post_sweeps = post_sweeps;
  mg->smoother = smoother;
  return mg->level_count();
}

SN_API int sn_mg_solve(void* handle, const double* b, double* x, double tolerance,
                       int max_iterations, int* iterations, double* relative_residual) {
  return static_cast<sn::Multigrid*>(handle)->solve(b, x, tolerance, max_iterations,
                                                     iterations, relative_residual);
}

SN_API int sn_mg_apply(void* handle, const double* x, double* y) {
  static_cast<sn::Multigrid*>(handle)->apply(x, y);
  return SN_OK;
}
