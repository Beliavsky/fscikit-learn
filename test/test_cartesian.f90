program test_cartesian
  use sklearn_cartesian,only:cartesian,cartesian_axis,cartesian_into
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  use,intrinsic::ieee_exceptions
  implicit none
  type(cartesian_axis)::axes(3),wide(1),single(2),empty(2),complex_axes(2)
  class(*),allocatable::grid(:,:),other(:,:)
  real(dp)::buffer(5,3),backing(10,6),nan,inf
  integer(int8)::small(2,3)
  integer(int64)::integers(2,1)
  logical::flags_before(size(ieee_all)),flags_after(size(ieee_all)),modes_before(size(ieee_all)),modes_after(size(ieee_all))
  type(ieee_status_type)::status
  axes(1)%values=[1_int64,2_int64,3_int64]
  axes(2)%values=[4._real32,5._real32];axes(3)%values=[6._dp,7._dp]
  grid=cartesian(axes)
  select type(grid)
  type is(real(dp))
    call require(all(shape(grid)==[12,3]),'mixed promotion and product shape')
    call require(all(grid(1,:)==[1,4,6]).and.all(grid(2,:)==[1,4,7]),'last axis changes fastest')
    call require(all(grid(12,:)==[3,5,7]),'last combination')
    axes(1)%values=[9_int64];call require(grid(1,1)==1,'owned output does not alias axes')
  class default;error stop 'unexpected cartesian promoted type'
  end select
  wide(1)%values=[9007199254740993_int64,-9007199254740993_int64];other=cartesian(wide)
  select type(other)
  type is(integer(int64));call require(all(other(:,1)==[9007199254740993_int64,-9007199254740993_int64]),'exact int64')
  class default;error stop 'int64 cartesian dtype lost'
  end select
  wide(1)%values=[130_int64,-129_int64];small=88;call cartesian_into(wide,small)
  call require(all(small(:,1)==[-126,127]).and.all(small(:,2:)==88),'narrow integer cast and extra columns')
  single(1)%values=[2._dp];single(2)%values=[3._dp];buffer=88
  call cartesian_into(single,buffer)
  call require(all(buffer(:,1)==2).and.all(buffer(:,2)==3).and.all(buffer(:,3)==88),'singleton row broadcast')
  backing=88;call cartesian_into(single,backing(1:10:2,1:6:2))
  call require(all(backing(1:10:2,1)==2).and.all(backing(2:10:2,:)==88),'noncontiguous output buffer')
  allocate(integer(int64)::empty(1)%values(0));empty(2)%values=[1._real32];other=cartesian(empty)
  select type(other)
  type is(real(dp));call require(all(shape(other)==[0,2]),'empty axes still promote dtype')
  class default;error stop 'empty promotion dtype lost'
  end select
  complex_axes(1)%values=[1_int16,2_int16];complex_axes(2)%values=[(1._real32,2._real32)]
  other=cartesian(complex_axes)
  select type(other)
  type is(complex(real32));call require(all(shape(other)==[2,2]),'small integer plus complex64 promotion')
  class default;error stop 'complex64 promotion lost'
  end select
  nan=ieee_value(0._dp,ieee_quiet_nan);inf=ieee_value(0._dp,ieee_positive_inf)
  wide(1)%values=[nan,inf]
  call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,flags_before);call ieee_get_halting_mode(ieee_all,modes_before)
  call cartesian_into(wide,integers)
  call ieee_get_flag(ieee_all,flags_after);call ieee_get_halting_mode(ieee_all,modes_after)
  call require(all(flags_before.eqv.flags_after).and.all(modes_before.eqv.modes_after),'complete IEEE state restored')
  call ieee_set_status(status)
  print *,'cartesian order, promotion, owned axes/output, buffers, casts and IEEE state: PASS'
end program
