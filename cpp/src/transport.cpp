// 電子の陽的移流拡散。streamer_drift_diffusion/_transport_kernel.py の忠実な移植。
//
// 面番号は軸方向面が先、半径面が後（face >= n_axial なら半径面）。
// radial は (nr+1, nz)、axial は (nr, nz+1) の C 順配列で、面番号を持つ。
// centered は (2, ncells) の C 順配列（0: 半径方向、1: 軸方向）。
#include <algorithm>
#include <cmath>
#include <vector>

#include "common.hpp"

namespace {

constexpr double MAX_FACE_RATIO = 2.;

struct Faces {
  index_t nr, nz;
  const index_t* radial;
  const index_t* axial;
  index_t r(index_t i, index_t j) const { return radial[i*nz + j]; }
  index_t a(index_t i, index_t j) const { return axial[i*(nz + 1) + j]; }
};

}  // namespace

SN_API int sn_transport_prepare(
    index_t nr, index_t nz, index_t n_faces,
    const double* speed, const double* coefficient, const std::uint8_t* gas,
    const index_t* radial, const index_t* axial, const index_t* low, const index_t* high,
    const std::uint8_t* low_gas, const std::uint8_t* high_gas, const std::uint8_t* interior,
    const double* area, const double* volume, const double* distance, const double* gain,
    double* advection, double* diffusion, double* absorption,
    double* transport_max_out, double* diffusion_max_out) {
  const Faces faces{nr, nz, radial, axial};
  int status = SN_OK;
#pragma omp parallel for schedule(static)
  for (index_t face = 0; face < n_faces; ++face) {
    const bool left_gas = low_gas[face] != 0, right_gas = high_gas[face] != 0;
    const double left = left_gas ? coefficient[low[face]] : 0.;
    const double right = right_gas ? coefficient[high[face]] : 0.;
    double value = left + right;
    if (interior[face] && value > 0.) value = 2.*left*right/value;
    diffusion[face] = value*area[face]/distance[face];
    advection[face] = speed[face]*area[face];
    absorption[face] = 0.;
    if (left_gas != right_gas) {
      const double outward = left_gas ? speed[face] : -speed[face];
      absorption[face] = area[face]*std::max(outward, 0.)*gain[face] + diffusion[face];
    }
    if (!(std::isfinite(advection[face]) && std::isfinite(diffusion[face])
          && std::isfinite(absorption[face]))) {
#pragma omp critical(sn_status)
      status = SN_NONFINITE;
    }
  }
  if (status != SN_OK) return status;

  // MSVC の OpenMP 2.0 には max リダクションがないので、スレッドごとの最大値をまとめる。
  double transport_max = 0., diffusion_max = 0.;
#pragma omp parallel
  {
    double local_transport = 0., local_diffusion = 0.;
#pragma omp for schedule(static)
    for (index_t j = 0; j < nz; ++j) {
      for (index_t i = 0; i < nr; ++i) {
        const index_t cell = i + nr*j;
        if (!gas[cell]) continue;
        const index_t list[4] = {faces.r(i, j), faces.r(i + 1, j), faces.a(i, j), faces.a(i, j + 1)};
        double diff = 0., drift = 0.;
        for (int side = 0; side < 4; ++side) {
          const index_t face = list[side];
          diff += diffusion[face];
          const double outward = (side % 2) ? advection[face] : -advection[face];
          drift += std::max(outward, 0.)*(interior[face] ? MAX_FACE_RATIO : gain[face]);
        }
        local_diffusion = std::max(local_diffusion, diff/volume[cell]);
        local_transport = std::max(local_transport, (diff + drift)/volume[cell]);
      }
    }
#pragma omp critical(sn_max)
    {
      diffusion_max = std::max(diffusion_max, local_diffusion);
      transport_max = std::max(transport_max, local_transport);
    }
  }
  if (!std::isfinite(transport_max)) return SN_NONFINITE;
  *transport_max_out = transport_max;
  *diffusion_max_out = diffusion_max;
  return SN_OK;
}

namespace {

void face_fluxes(index_t nr, index_t n_faces, index_t n_axial,
                 const double* old, const std::uint8_t* centered, index_t n_cells,
                 const index_t* low, const index_t* high, const std::uint8_t* low_gas,
                 const std::uint8_t* interior, const double* area,
                 const double* advection, const double* diffusion, const double* absorption,
                 const index_t* boundary_sources, const double* width_r, const double* width_z,
                 const double* rh, double dt, double* flux) {
#pragma omp parallel for schedule(static)
  for (index_t face = 0; face < n_faces; ++face) {
    double value = 0.;
    if (interior[face]) {
      const index_t left = low[face], right = high[face];
      const double difference = old[right] - old[left];
      const double flow = advection[face];
      value = -diffusion[face]*difference;
      if (flow != 0.) {
        const int axis = face >= n_axial ? 0 : 1;
        const index_t step = axis == 0 ? 1 : nr;
        index_t donor, other, upwind;
        double direction;
        if (flow > 0.) {
          donor = left; other = right; upwind = left - step; direction = 1.;
        } else {
          donor = right; other = left; upwind = right + step; direction = -1.;
        }
        double w_donor, w_other;
        if (axis == 0) {
          w_donor = width_r[donor % nr]; w_other = width_r[other % nr];
        } else {
          w_donor = width_z[donor / nr]; w_other = width_z[other / nr];
        }
        const double h_down = .5*(w_donor + w_other);
        const double downwind = direction*difference/h_down;
        double slope = downwind;
        if (centered[axis*n_cells + donor]) {
          const double w_up = axis == 0 ? width_r[upwind % nr] : width_z[upwind / nr];
          const double h_up = .5*(w_donor + w_up);
          const double up = (old[donor] - old[upwind])/h_up;
          const double central = (old[other] - old[upwind])/(h_up + h_down);
          slope = 0.;
          if ((up > 0. && downwind > 0.) || (up < 0. && downwind < 0.)) {
            const double magnitude = std::min(std::min(2.*std::abs(up), 2.*std::abs(downwind)),
                                              std::abs(central));
            slope = up > 0. ? magnitude : -magnitude;
          }
        } else if (axis == 0 && donor % nr == 0) {
          slope *= 2.*rh[0]/(rh[0] + rh[1]);
        }
        const double center = old[donor];
        double density = center + slope*.5*(w_donor - dt*std::abs(flow)/area[face]);
        density = std::min(std::max(density, 0.), MAX_FACE_RATIO*center);
        value += flow*density;
      }
    } else if (absorption[face] != 0.) {
      const index_t donor = low_gas[face] ? low[face] : high[face];
      const double rate = absorption[face]*old[donor];
      value = low_gas[face] ? rate : -rate;
    }
    flux[face] = value;
  }
  // 境界面へ単位面積当たりの流束を写す（写し元は気体間面で、上のループで確定済み）。
#pragma omp parallel for schedule(static)
  for (index_t face = 0; face < n_faces; ++face) {
    const index_t source = boundary_sources[face];
    if (source >= 0) flux[face] = flux[source]*area[face]/area[source];
  }
}

}  // namespace

SN_API int sn_transport_update(
    index_t nr, index_t nz, index_t n_faces, index_t n_axial,
    const double* old, const std::uint8_t* gas, const std::uint8_t* centered,
    const index_t* radial, const index_t* axial, const index_t* low, const index_t* high,
    const std::uint8_t* low_gas, const std::uint8_t* interior,
    const double* area, const double* volume,
    const double* advection, const double* diffusion, const double* absorption,
    const index_t* boundary_kind, const index_t* boundary_sources,
    const double* width_r, const double* width_z, const double* rh, double dt,
    double* out, double* losses_out) {
  const index_t n_cells = nr*nz;
  std::vector<double> flux(static_cast<size_t>(n_faces));
  face_fluxes(nr, n_faces, n_axial, old, centered, n_cells, low, high, low_gas, interior, area,
              advection, diffusion, absorption, boundary_sources, width_r, width_z, rh, dt,
              flux.data());
  // 流出数は面番号順に直列で足す（Python と同じ加算順）。
  double losses[3] = {0., 0., 0.};
  for (index_t face = 0; face < n_faces; ++face) {
    if (!interior[face]) losses[boundary_kind[face]] += low_gas[face] ? flux[face] : -flux[face];
  }
  const Faces faces{nr, nz, radial, axial};
#pragma omp parallel for schedule(static)
  for (index_t j = 0; j < nz; ++j) {
    for (index_t i = 0; i < nr; ++i) {
      const index_t cell = i + nr*j;
      double value = old[cell];
      if (gas[cell]) {
        const double net = (flux[faces.r(i, j)] - flux[faces.r(i + 1, j)]
                            + flux[faces.a(i, j)] - flux[faces.a(i, j + 1)]);
        value += dt*net/volume[cell];
      }
      out[cell] = value;
    }
  }
  const double scale = 2.*3.14159265358979323846*dt;
  for (int k = 0; k < 3; ++k) losses_out[k] = scale*losses[k];
  for (index_t cell = 0; cell < n_cells; ++cell) {
    if (!std::isfinite(out[cell])) return SN_NONFINITE;
  }
  for (int k = 0; k < 3; ++k) {
    if (!std::isfinite(losses_out[k])) return SN_NONFINITE;
  }
  return SN_OK;
}
