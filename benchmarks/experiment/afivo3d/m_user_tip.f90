!> 同軸円筒の実験の 3 次元計算：直径 2 mm の線の先端 1.5 mm だけが露出し、残りはカプトンで覆われている。
!> 対称性を使い、断面の 1/4（x>0, y>0）だけを解く。線の軸は x=y=0、線は z<tip%z_end にある。
!>  - 線（覆われた部分も含む）は印加電圧、半径 30 mm の円筒は 0 V の等電位面（カプトンの誘電率は無視）。
!>  - 覆われた部分の近くでは電離と光電離の放出を止める（カプトンが放電を露出部に限る、という仮定）。
!>    止める範囲は、露出部の端から後ろへ 45 度で広がり、線の表面から最大 tip%cover_rmax まで。
module m_user
  use m_af_all
  use m_types
  use m_config
  use m_user_methods

  implicit none
  private

  real(dp) :: wire_r = 1e-3_dp, outer_r = 30e-3_dp, z_end = 24e-3_dp
  real(dp) :: corner_r = 0.2e-3_dp, exposed_len = 1.5e-3_dp, cover_rmax = 4e-3_dp

  public :: user_initialize

contains

  subroutine user_initialize(cfg, tree)
    type(CFG_t), intent(inout) :: cfg
    type(af_t), intent(inout) :: tree

    call CFG_add_get(cfg, "tip%wire_r", wire_r, "Wire radius (m)")
    call CFG_add_get(cfg, "tip%outer_r", outer_r, "Grounded cylinder radius (m)")
    call CFG_add_get(cfg, "tip%z_end", z_end, "z of the free end of the wire (m)")
    call CFG_add_get(cfg, "tip%corner_r", corner_r, "Edge rounding of the flat end (m)")
    call CFG_add_get(cfg, "tip%exposed_len", exposed_len, "Exposed length (m)")
    call CFG_add_get(cfg, "tip%cover_rmax", cover_rmax, &
         "Max. distance from the covered wire in which ionization is off (m)")

    user_lsf => tip_lsf
    user_lsf_bc => tip_potential
    user_ionization_region => tip_ionization_region
    user_potential_bc => tip_bc
  end subroutine user_initialize

  real(dp) function wire_lsf(r)
    real(dp), intent(in) :: r(NDIM)
    real(dp)             :: q(2)
    q(1) = norm2(r(1:2)) - (wire_r - corner_r)
    q(2) = r(3) - (z_end - corner_r)
    wire_lsf = norm2(max(q, 0.0_dp)) + min(maxval(q), 0.0_dp) - corner_r
  end function wire_lsf

  real(dp) function tip_lsf(r)
    real(dp), intent(in) :: r(NDIM)
    tip_lsf = min(wire_lsf(r), outer_r - norm2(r(1:2)))
  end function tip_lsf

  real(dp) function tip_potential(r)
    use m_field, only: current_voltage
    real(dp), intent(in) :: r(NDIM)
    if (wire_lsf(r) < outer_r - norm2(r(1:2))) then
       tip_potential = current_voltage
    else
       tip_potential = 0.0_dp
    end if
  end function tip_potential

  !> Negative where ionization is switched off (next to the covered wire)
  real(dp) function tip_ionization_region(r)
    real(dp), intent(in) :: r(NDIM)
    real(dp)             :: s
    s = (z_end - exposed_len) - r(3)
    if (s > 0) then
       tip_ionization_region = norm2(r(1:2)) - wire_r - min(s, cover_rmax)
    else
       tip_ionization_region = 1.0_dp
    end if
  end function tip_ionization_region

  !> Symmetry planes and z-ends: zero Neumann. Far x, y sides (outside the
  !> grounded cylinder): zero potential
  subroutine tip_bc(box, nb, iv, coords, bc_val, bc_type)
    type(box_t), intent(in) :: box
    integer, intent(in)     :: nb
    integer, intent(in)     :: iv
    real(dp), intent(in)    :: coords(NDIM, box%n_cell**(NDIM-1))
    real(dp), intent(out)   :: bc_val(box%n_cell**(NDIM-1))
    integer, intent(out)    :: bc_type

    bc_val = 0.0_dp
    if (af_neighb_dim(nb) < NDIM .and. .not. af_neighb_low(nb)) then
       bc_type = af_bc_dirichlet
    else
       bc_type = af_bc_neumann
    end if
  end subroutine tip_bc

end module m_user
