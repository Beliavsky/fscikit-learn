program test_fast_logdet
  use sklearn_determinant,only:fast_logdet
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf,ieee_quiet_nan,ieee_is_nan, &
    ieee_is_finite,ieee_next_after
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp)::a(2,2),copy(2,2),a3(3,3),value,inf,nan,small
  real(dp),allocatable::empty(:,:),backing(:,:)
  logical::flags_before(size(ieee_all)),flags_after(size(ieee_all)),modes_before(size(ieee_all)),modes_after(size(ieee_all))
  type(ieee_status_type)::status
  allocate(empty(0,0));call require(fast_logdet(empty)==0,'empty determinant is one')
  a(1,:)=[5._dp,1._dp];a(2,:)=[2._dp,8._dp];copy=a
  value=fast_logdet(a);call require(abs(value-log(38._dp))<1.e-14_dp.and.all(a==copy),'positive determinant and ownership')
  a(1,:)=[0._dp,1._dp];a(2,:)=[-1._dp,0._dp]
  call require(fast_logdet(a)==0,'positive nonsymmetric determinant with row pivot')
  a(2,1)=1;value=fast_logdet(a)
  call require(.not.ieee_is_finite(value).and.value<0,'negative determinant maps to negative infinity')
  a(1,:)=[1._dp,2._dp];a(2,:)=[2._dp,4._dp];value=fast_logdet(a)
  call require(.not.ieee_is_finite(value).and.value<0,'singular determinant')
  a=0;a(1,1)=1.e200_dp;a(2,2)=1.e200_dp
  call require(abs(fast_logdet(a)-400*log(10._dp))<2.e-13_dp,'log avoids determinant product overflow')
  small=ieee_next_after(0._dp,1._dp)
  a(1,:)=[2*small,1._dp];a(2,:)=[small,1._dp]
  call require(abs(fast_logdet(a)-log(2*small))<1.e-13_dp,'configured Source subnormal pivot guard')
  allocate(backing(4,4));backing=-999;backing(1:4:2,1:4:2)=copy
  call require(abs(fast_logdet(backing(1:4:2,1:4:2))-log(38._dp))<1.e-14_dp,'noncontiguous matrix')
  inf=ieee_value(0._dp,ieee_positive_inf);nan=ieee_value(0._dp,ieee_quiet_nan)
  call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,flags_before);call ieee_get_halting_mode(ieee_all,modes_before)
  a(1,:)=[inf,1._dp];a(2,:)=[inf,1._dp];value=fast_logdet(a)
  call ieee_get_flag(ieee_all,flags_after);call ieee_get_halting_mode(ieee_all,modes_after)
  call require(all(flags_before.eqv.flags_after).and.all(modes_before.eqv.modes_after),'complete IEEE state restored')
  call require(.not.ieee_is_finite(value).and.value>0,'Source zero SCAL overwrites infinite multiplier')
  call ieee_set_status(status)
  a=0;a(1,1)=nan;a(2,2)=1
  call require(ieee_is_nan(fast_logdet(a)),'positive sign with NaN log determinant')
  a(1,:)=[0._dp,nan];a(2,:)=[1._dp,1._dp];value=fast_logdet(a)
  call require(.not.ieee_is_finite(value).and..not.ieee_is_nan(value).and.value<0,'NaN does not bypass negative sign')
  a3(1,:)=[-1._dp,1._dp,1._dp];a3(2,:)=[nan,0._dp,-inf];a3(3,:)=[-inf,1._dp,1._dp]
  call require(ieee_is_nan(fast_logdet(a3)),'Source unordered scalar pivot comparison')
  print *,'fast_logdet signs, pivots, subnormals, nonfinites, ownership and IEEE state: PASS'
end program
