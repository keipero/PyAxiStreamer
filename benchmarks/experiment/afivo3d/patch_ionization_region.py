"""afivo-streamer のコピーに、電離を止める領域のフック（user_ionization_region）を加える。使い方: python3 patch... <root>"""
import sys
root = sys.argv[1]
def sub(f, pairs):
    p = f"{root}/src/{f}"; s = open(p).read()
    for a, b in pairs:
        assert s.count(a) == 1, (f, a, s.count(a))
        s = s.replace(a, b)
    open(p, "w").write(s)
sub("m_user_methods.f90", [("  !< [method_list]\n\n  integer, parameter",
"""  !> Ionization (and photon emission) is switched off where this is negative
  procedure(mg_func_lsf), pointer :: user_ionization_region => null()
  !< [method_list]

  integer, parameter""")])
sub("m_fluid.f90", [
("    use m_transport_data\n    type(box_t), intent(inout) :: box\n    real(dp), intent(in)       :: dt\n",
 "    use m_transport_data\n    use m_user_methods, only: user_ionization_region\n    type(box_t), intent(inout) :: box\n    real(dp), intent(in)       :: dt\n"),
("    ! Note that this routine updates its rates argument\n",
"""    if (associated(user_ionization_region)) then
       ix = 0
       do KJI_DO(1,nc)
          ix = ix + 1
          if (user_ionization_region(af_r_cc(box, [IJK])) < 0) then
             where (reactions(1:n_reactions)%reaction_type == ionization_reaction)
                rates(ix, :) = 0.0_dp
             end where
          end if
       end do; CLOSE_DO
    end if

    ! Note that this routine updates its rates argument
""")])
sub("m_photoi.f90", [
("    use m_gas\n    type(box_t), intent(inout) :: box\n    real(dp), intent(in)       :: coeff(:)\n    integer                    :: IJK, nc\n    real(dp)                   :: fld, Td",
 "    use m_gas\n    use m_user_methods, only: user_ionization_region\n    type(box_t), intent(inout) :: box\n    real(dp), intent(in)       :: coeff(:)\n    integer                    :: IJK, nc\n    real(dp)                   :: fld, Td"),
("       if (tmp < 0) tmp = 0\n       box%cc(IJK, i_rhs) = tmp\n",
"""       if (tmp < 0) tmp = 0
       if (associated(user_ionization_region)) then
          if (user_ionization_region(af_r_cc(box, [IJK])) < 0) tmp = 0
       end if
       box%cc(IJK, i_rhs) = tmp
""")])
sub("m_refine.f90", [
("       adx   = max_dx * alpha\n       elec_dens",
"""       if (associated(user_ionization_region)) then
          if (user_ionization_region(af_r_cc(box, [IJK])) < 0) alpha = 0.0_dp
       end if

       adx   = max_dx * alpha
       elec_dens"""),
("    use m_streamer\n    use m_geometry\n    use m_init_cond\n    use m_gas\n    use m_lookup_table\n    use m_transport_data\n    type(box_t), intent(in) :: box\n    !> Refinement flags",
 "    use m_streamer\n    use m_geometry\n    use m_init_cond\n    use m_gas\n    use m_lookup_table\n    use m_transport_data\n    use m_user_methods, only: user_ionization_region\n    type(box_t), intent(in) :: box\n    !> Refinement flags")])
print("patched")
