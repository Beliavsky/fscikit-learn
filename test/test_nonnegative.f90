program test_nonnegative
  use sklearn_nonnegative,only:make_nonnegative
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int8,int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_negative_inf,ieee_is_nan
  use,intrinsic::ieee_exceptions
  implicit none
  class(*),allocatable::s,v(:),m(:,:),t(:,:,:)
  real(dp)::x(2,4),before(2,4)
  type(csr_matrix)::a,b
  type(ieee_status_type)::status
  logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
  x(1,:)=[-2._dp,99._dp,1._dp,99._dp];x(2,:)=[0._dp,99._dp,3._dp,99._dp];before=x
  call make_nonnegative(x(:,1:4:2),m)
  select type(m)
  type is(real(dp));call require(all(m==reshape([0._dp,2._dp,3._dp,5._dp],[2,2])),'dense shift')
  class default;error stop 'real64 dtype'
  end select
  call require(all(x==before),'owned output preserves input')
  call make_nonnegative([(-127_int8-1_int8),0_int8,127_int8],v)
  select type(v)
  type is(integer(int8));call require(all(v==[0_int8,(-127_int8-1_int8),-1_int8]),'weak default integer wrap')
  class default;error stop 'int8 dtype'
  end select
  call make_nonnegative([.false.,.true.],v,3_int8)
  select type(v)
  type is(integer(int8));call require(all(v==[3_int8,4_int8]),'logical strong threshold promotion')
  class default;error stop 'promoted int8 dtype'
  end select
  call make_nonnegative([1._real32,2._real32],v,0._dp)
  select type(v)
  type is(real(real32));call require(all(v==[1,2]),'no-shift keeps original dtype')
  class default;error stop 'unchanged real32 dtype'
  end select
  call make_nonnegative([-1._real32,2._real32],v,0._dp)
  select type(v)
  type is(real(dp));call require(all(v==[0,3]),'shifted strong threshold dtype')
  class default;error stop 'shifted real64 dtype'
  end select
  call make_nonnegative(cmplx(-1._dp,3._dp,dp),s)
  select type(s)
  type is(complex(dp));call require(s==0,'complex scalar shift')
  class default;error stop 'complex scalar dtype'
  end select
  call make_nonnegative(reshape([-1,0,1,2],[1,2,2]),t)
  select type(t)
  type is(integer);call require(all(t==reshape([0,1,2,3],[1,2,2])),'rank-three integer shift')
  class default;error stop 'rank-three dtype'
  end select
  a=csr_from_arrays(2,2,[1,4,4],[2,2,1],[-2._dp,3._dp,-0._dp]);call make_nonnegative(a,b)
  call require(all(a%indptr==[1,3,3]).and.all(a%indices==[1,2]),'CSR minimum canonicalizes caller')
  call require(all(a%data==[0,1]).and.all(b%data==a%data),'duplicates sum before sparse minimum')
  b%data=9;call require(all(a%data==[0,1]),'owned CSR output independent of canonical caller')
  call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  call make_nonnegative(ieee_value(0._dp,ieee_negative_inf),s)
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'complete IEEE state restored')
  select type(s)
  type is(real(dp));call require(ieee_is_nan(s),'nonfinite shift gives source NaN')
  class default;error stop 'nonfinite dtype'
  end select
  call ieee_set_status(status)
  print *,'make_nonnegative promotion, ranks, ownership, wrap, CSR canonicalization and IEEE: PASS'
end program
