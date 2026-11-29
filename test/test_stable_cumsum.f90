program test_stable_cumsum
  use sklearn_cumulative,only:stable_cumsum
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_is_negative,ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp),allocatable::out(:),matrix(:,:),empty(:,:),backing(:,:)
  real(dp)::x(2,3)
  integer(int64)::wide(2)
  logical::bad,flags_before(size(ieee_all)),flags_after(size(ieee_all))
  logical::modes_before(size(ieee_all)),modes_after(size(ieee_all))
  type(ieee_status_type)::status
  call stable_cumsum([1.e16_dp,1._dp,-1.e16_dp,1._dp,1.e16_dp,1._dp,-1.e16_dp,1._dp],out,unstable=bad)
  call require(all(out==[1.e16_dp,1.e16_dp,0._dp,1._dp,1.e16_dp,1.e16_dp,0._dp,1._dp]).and.bad, &
    'Source sequential sum and instability flag')
  call stable_cumsum([1.e8_real32,1._real32,-1.e8_real32],out,unstable=bad)
  call require(out(3)==1.and..not.bad,'float32 accumulates in double precision')
  wide=[9007199254740993_int64,-9007199254740992_int64]
  call stable_cumsum(wide,out);call require(out(2)==0,'int64 casts before accumulation')
  call stable_cumsum([.true.,.false.,.true.],out)
  call require(all(out==[1,1,2]),'boolean conversion')
  call stable_cumsum(-0._dp,out,axis=-1)
  call require(size(out)==1.and.ieee_is_negative(out(1)),'scalar negative zero preserved')
  x(1,:)=[1._dp,2._dp,3._dp];x(2,:)=[4._dp,5._dp,6._dp]
  call stable_cumsum(x,out);call require(all(out==[1,3,6,10,15,21]),'matrix flatten uses C order')
  call stable_cumsum(x,matrix,axis=-2,unstable=bad)
  call require(all(matrix(2,:)==[5,7,9]).and..not.bad,'zero-based first axis and negative alias')
  call stable_cumsum(x,matrix,axis=-1,unstable=bad)
  call require(all(matrix(1,:)==[1,3,6]).and.all(matrix(2,:)==[4,9,15]).and..not.bad,'second axis')
  allocate(backing(4,6));backing=-999;backing(1:4:2,1:6:2)=x
  call stable_cumsum(backing(1:4:2,1:6:2),out)
  call require(all(out==[1,3,6,10,15,21]),'noncontiguous section')
  allocate(empty(3,0));call stable_cumsum(empty,matrix,axis=0,unstable=bad)
  call require(all(shape(matrix)==[3,0]).and..not.bad,'empty nonreduced axis')
  deallocate(empty);allocate(empty(0,3));call stable_cumsum(empty,matrix,axis=1,unstable=bad)
  call require(all(shape(matrix)==[0,3]).and..not.bad,'empty rows with second-axis accumulation')
  call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,flags_before);call ieee_get_halting_mode(ieee_all,modes_before)
  call stable_cumsum([huge(1._dp),huge(1._dp),-huge(1._dp)],out,unstable=bad)
  call ieee_get_flag(ieee_all,flags_after);call ieee_get_halting_mode(ieee_all,modes_after)
  call require(all(flags_before.eqv.flags_after).and.all(modes_before.eqv.modes_after),'complete IEEE state restored')
  call require(.not.ieee_is_finite(out(3)).and..not.bad,'quiet overflow and equal infinities')
  call ieee_set_status(status)
  print *,'stable cumulative sums, dtypes, axes, warning flag and IEEE state: PASS'
end program
