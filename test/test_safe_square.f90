program test_safe_square
  use sklearn_safe_square,only:safe_sqr,safe_sqr_inplace
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_negative
  use,intrinsic::ieee_exceptions
  implicit none
  integer::i
  real(dp)::x(4,4),before(4,4)
  real(dp),allocatable::y(:,:),v(:)
  integer(int8),allocatable::b(:)
  integer(int16),allocatable::s(:)
  integer,allocatable::d(:)
  integer(int64),allocatable::q(:)
  type(csr_matrix)::a,c
  type(ieee_status_type)::status
  logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
  x=reshape([(real(i,dp),i=1,16)],[4,4])
  before=x;y=safe_sqr(x(1:4:2,1:4:2))
  call require(all(y==before(1:4:2,1:4:2)**2).and.all(x==before),'owned square preserves input')
  call safe_sqr_inplace(x(1:4:2,1:4:2))
  call require(all(x(1:4:2,1:4:2)==y).and.all(x(2:4:2,:)==before(2:4:2,:)),'noncontiguous square')
  b=safe_sqr([127_int8,(-127_int8-1_int8),12_int8]);call require(all(b==[1_int8,0_int8,-112_int8]),'int8 wrap')
  s=safe_sqr([32767_int16,(-32767_int16-1_int16)]);call require(all(s==[1_int16,0_int16]),'int16 wrap')
  d=safe_sqr([huge(0),-huge(0)-1]);call require(all(d==[1,0]),'int32 wrap')
  q=safe_sqr([huge(0_int64),-huge(0_int64)-1,9007199254740993_int64])
  call require(all(q==[1_int64,0_int64,18014398509481985_int64]),'exact int64 modular square')
  b=safe_sqr([.true.,.false.]);call require(all(b==[1_int8,0_int8]),'logical promotes to int8')
  a=csr_from_arrays(2,100000000,[1,4,4],[3,3,1],[2._dp,-3._dp,-0._dp]);c=safe_sqr(a)
  call require(all(a%data==[2._dp,-3._dp,0._dp]).and.all(c%data==[4._dp,9._dp,0._dp]),'CSR stored duplicates')
  call require(all(c%indices==a%indices).and.all(c%indptr==a%indptr),'CSR storage preserved')
  call safe_sqr_inplace(a);call require(all(c%data==a%data),'CSR in-place')
  call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  v=safe_sqr([huge(1._dp),-0._dp,tiny(1._dp)])
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'complete IEEE state restored')
  call require(.not.ieee_is_finite(v(1)).and..not.ieee_is_negative(v(2)).and.v(3)==0,'overflow, signed zero, underflow')
  call ieee_set_status(status)
  print *,'safe square dtypes, modular arithmetic, ownership, views, CSR and IEEE state: PASS'
end program
