! Internal quiet-IEEE primitives shared by weighted estimators and reductions.
module sklearn_ieee_math
  use sklearn_common, only: dp
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_is_negative,ieee_value, &
    ieee_quiet_nan,ieee_positive_inf,ieee_negative_inf
  implicit none
  private
  public :: ieee_difference,ieee_product,ieee_quotient,ieee_total,ieee_mean,ieee_argmax
contains
  real(dp) function ieee_difference(a,b) result(value)
    real(dp), intent(in) :: a,b
    real(dp) :: half
    value=ieee_value(0._dp,ieee_quiet_nan)
    if(ieee_is_nan(a).or.ieee_is_nan(b)) return
    if(.not.ieee_is_finite(a).or..not.ieee_is_finite(b)) then
      if(a==b) return
      if(a>0.and..not.ieee_is_finite(a).or.b<0.and..not.ieee_is_finite(b)) then
        value=ieee_value(0._dp,ieee_positive_inf)
      else
        value=ieee_value(0._dp,ieee_negative_inf)
      end if
    else
      if((a>0.and.b<0).or.(a<0.and.b>0)) then
        if(max(abs(a),abs(b))>huge(a)*.5_dp) then
          ! Power-of-two scaling preserves the rounded result at the overflow
          ! boundary. Comparing a with HUGE+b can report infinity too early.
          half=a*.5_dp-b*.5_dp
          if(abs(half)>huge(a)*.5_dp) then
            value=ieee_value(0._dp,ieee_positive_inf)
            if(half<0) value=-value
          else
            value=half*2
          end if
          return
        end if
      end if
      value=a-b
    end if
  end function
  real(dp) function ieee_product(a,b) result(value)
    real(dp), intent(in) :: a,b
    real(dp)::half
    integer::power
    value=ieee_value(0._dp,ieee_quiet_nan)
    if(ieee_is_nan(a).or.ieee_is_nan(b)) return
    if(.not.ieee_is_finite(a).or..not.ieee_is_finite(b)) then
      if(a==0.or.b==0) return
      value=ieee_value(0._dp,ieee_positive_inf)
      if(ieee_is_negative(a).neqv.ieee_is_negative(b)) value=-value
    else
      power=exponent(a)+exponent(b)
      if(power>maxexponent(a))then
        if(power>maxexponent(a)+1)then
          value=ieee_value(0._dp,ieee_positive_inf)
          if(ieee_is_negative(a).neqv.ieee_is_negative(b)) value=-value
          return
        end if
        ! A rounded HUGE/a bound can miss the last half-ulp overflow.
        ! Multiply normal fractions, then restore half the exponent: this
        ! stays finite and preserves the product's single rounding step.
        half=scale(fraction(a)*fraction(b),power-1)
        if(abs(half)>huge(a)*.5_dp)then
          value=ieee_value(0._dp,ieee_positive_inf)
          if(ieee_is_negative(a).neqv.ieee_is_negative(b))value=-value
        else
          value=half*2
        end if
        return
      end if
      value=a*b
    end if
  end function

  real(dp) function ieee_quotient(a,b) result(value)
    real(dp), intent(in) :: a,b
    value=ieee_value(0._dp,ieee_quiet_nan)
    if(ieee_is_nan(a).or.ieee_is_nan(b)) return
    if(.not.ieee_is_finite(a).and..not.ieee_is_finite(b)) return
    if(b==0) then
      if(a==0) return
      value=ieee_value(0._dp,ieee_positive_inf)
      if(ieee_is_negative(a).neqv.ieee_is_negative(b)) value=-value
      return
    end if
    if(abs(b)<1) then
      if(abs(a)>huge(a)*abs(b)) then
        value=ieee_value(0._dp,ieee_positive_inf)
        if(ieee_is_negative(a).neqv.ieee_is_negative(b)) value=-value
        return
      end if
    end if
    value=a/b
  end function
  real(dp) function ieee_total(values) result(value)
    real(dp), intent(in) :: values(:)
    integer :: j
    value=0
    do j=1,size(values)
      value=ieee_difference(value,-values(j))
    end do
  end function
  real(dp) function ieee_mean(values,weights) result(value)
    real(dp), intent(in) :: values(:)
    real(dp), intent(in), optional :: weights(:)
    integer :: j
    value=0
    if(present(weights)) then
      do j=1,size(values)
        value=ieee_difference(value,-ieee_product(values(j),weights(j)))
      end do
      value=ieee_quotient(value,ieee_total(weights))
    else
      value=ieee_quotient(ieee_total(values),real(size(values),dp))
    end if
  end function
  integer function ieee_argmax(values) result(index_)
    real(dp), intent(in) :: values(:)
    integer :: j
    index_=1
    do j=2,size(values)
      if(ieee_is_nan(values(index_))) return
      if(ieee_is_nan(values(j))) then
        index_=j; return
      end if
      if(values(j)>values(index_)) index_=j
    end do
  end function
end module
