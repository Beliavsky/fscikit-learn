! sklearn 1.6.1 utils/extmath.py fast_logdet (BSD-3-Clause).
! Native typed/IEEE adapter is MIT; LU core retains its OpenBLAS notice.
module sklearn_determinant
  use sklearn_common,only:dp
  use sklearn_logdet_core,only:factor_logdet
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_negative_inf
  implicit none
  private
  public::fast_logdet
contains
  real(dp) function fast_logdet(a)result(value)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::lu(:,:)
    integer,allocatable::pivots(:)
    integer::info,sign_det
    call factor_logdet(a,lu,pivots,info,sign_det,value)
    if(sign_det<=0)value=ieee_value(0._dp,ieee_negative_inf)
  end function
end module
