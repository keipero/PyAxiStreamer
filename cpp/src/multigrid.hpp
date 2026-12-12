// 構造格子（r-z、セル中心、5点）の対称正定値系を、マルチグリッド前処理付き共役勾配法で解く。
//
// 行列は (A x)_c = diag_c x_c - Σ coupling x_nb。Python の grid.conductance_matrix と同じで、
// diag は「結合を足し込む前の対角」（conductance_matrix の diagonal 引数）を渡す。
// 非活性セル（電極内など）は結合 0・対角だけの行で、粗格子補正の対象から外す。
//
// 粗格子は 2x2（片方向が 1 なら 1x2）にセルを併合する。粗格子の演算子は既定で幾何的に
// 作り直す（rediscretize）: 併合したセル境界を横切る結合の和に「細格子の中心間距離 /
// 粗格子の中心間距離」を掛け、境界項は方向ごとに「細格子の幅 / 粗格子の幅」を掛け、
// 体積項（Helmholtz の κ²V）はそのまま足す。伸張格子・電極でも 5 点のまま保たれる。
// 格子間の移送は、伸張格子のセル中心座標で重みを決める双線形補間 P と、その転置 R = P^T。
// 平滑化は z 方向と r 方向の線 Gauss-Seidel（縞順）。前平滑と後平滑を逆順にして対称に保つ。
//
// 前処理（V サイクル）の内部は単精度（real = float）でメモリの読み書きを半分にする。
// 外側の CG・行列積・停止判定は倍精度なので、解の精度は倍精度の直接法と同等になる。
#pragma once
#include <vector>

#include "common.hpp"

namespace sn {

using real = float;

// 細格子の 1 方向の各列（または行）から、粗格子の自セル own と隣 neighbor への補間重み。
struct Transfer1D {
  std::vector<index_t> own, neighbor;  // neighbor = -1 なら隣なし
  std::vector<real> weight;            // 隣への重み（自セルへは 1 - weight）
  // 粗格子の各列が受け取る細格子の列と重み（CSR）。制限 R = P^T に使う。
  std::vector<index_t> start, fine;
  std::vector<real> fine_weight;
};

struct Level {
  index_t nr = 0, nz = 0;
  std::vector<real> diag;   // 結合を含む全対角 (nr*nz)
  std::vector<real> cr;     // (i,j)-(i+1,j) の結合。添字 i + (nr-1)*j
  std::vector<real> cz;     // (i,j)-(i,j+1) の結合。添字 i + nr*j
  std::vector<std::uint8_t> active;
  // 幾何と、対角の内訳（粗格子を作るときだけ使う。倍精度）
  std::vector<double> r_faces, z_faces, rh, zh;
  std::vector<double> diag64, cr64, cz64, boundary_r, boundary_z, volume_term;
  Transfer1D to_coarse_r, to_coarse_z;  // このレベルから次の粗いレベルへの移送
  // 線平滑化の Thomas 法の消去係数（行列は固定なので前計算）: x_k = (rhs_k + lower_k x_{k-1}) inv_k の
  // 前進消去と x_k += g_k x_{k+1} の後退代入に使う。z 線（列ごと）と r 線（行ごと）。
  std::vector<real> z_g, z_inv, r_g, r_inv;
  std::vector<real> x, b, r;  // 作業配列
  index_t n() const { return nr*nz; }
};

class Multigrid {
 public:
  // cr: (nr-1)*nz、cz: nr*(nz-1)、diagonal: nr*nz（結合を含まない対角）。
  // r_faces: nr+1、z_faces: nz+1。boundary_r/z: 対角のうち r/z 方向の境界面に由来する部分
  // （nullptr なら 0）。残り diagonal - boundary_r - boundary_z を体積項として扱う。
  Multigrid(index_t nr, index_t nz, const double* cr, const double* cz,
            const double* diagonal, const std::uint8_t* active,
            const double* r_faces, const double* z_faces,
            const double* boundary_r, const double* boundary_z,
            bool rediscretize = true, bool bilinear = true);

  // A x = b を解く。x は初期値（前回の解など）を与え、解で上書きする。
  // 停止条件は max|b - A x| <= tolerance * max|b|（Python 側の残差検査と同じ尺度）。
  // 戻り値は SN_OK か SN_SOLVER（maxit 回で収束しない）。
  int solve(const double* b, double* x, double tolerance, int max_iterations,
            int* iterations, double* relative_residual);

  // 倍精度の細格子行列で y = A x。
  void apply(const double* x, double* y) const;
  index_t size() const { return nr_*nz_; }
  int level_count() const { return static_cast<int>(levels_.size()); }

  int pre_sweeps = 1, post_sweeps = 1;
  // 0: z線+r線（既定。伸張格子でも頑健）, 1: z線のみ（軸方向に伸張した縦長セルで収束が落ちる）,
  // 2: 赤黒点 Gauss-Seidel（等間隔格子向け）
  int smoother = 0;

 private:
  void coarsen(Level& fine, Level& coarse) const;
  static void build_transfer(const std::vector<double>& fine_centers,
                             const std::vector<double>& coarse_centers, index_t factor,
                             bool bilinear, Transfer1D& transfer);
  static void factor_lines(Level& level);
  static void residual(Level& level);
  static void smooth_z_lines(Level& level, int color);
  static void smooth_r_lines(Level& level, int color);
  static void smooth_points(Level& level, int color);
  void smooth(Level& level, bool reverse) const;
  static void restrict_residual(const Level& fine, Level& coarse);
  static void prolongate(const Level& coarse, Level& fine);
  void vcycle(std::size_t depth);
  void factor_coarsest();
  void solve_coarsest(Level& level) const;

  index_t nr_, nz_;
  bool rediscretize_, bilinear_;
  std::vector<double> diag_, cr_, cz_;  // 倍精度の細格子行列（CG の行列積用）
  std::vector<Level> levels_;
  std::vector<double> coarse_factor_;  // 最粗レベルの密 Cholesky 分解（下三角、行優先）
  std::vector<double> r_, z_, p_, q_, r_old_, best_;  // 柔軟 PCG の作業配列（best_ は最良の解）
};

}  // namespace sn
