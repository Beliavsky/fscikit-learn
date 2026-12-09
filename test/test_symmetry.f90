program test_symmetry
  use sklearn_common,only:dp,require
  use sklearn_symmetry,only:check_symmetric
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_csr
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf,ieee_is_nan
  use,intrinsic::ieee_exceptions
  implicit none
  type(csr_matrix)::x,y
  type(csc_matrix)::c,d
  real(dp)::a(2,2)
  real(dp),allocatable::b(:,:)
  logical::symmetric,modes(5),raised(5),after_modes(5),after_flags(5)
  type(ieee_status_type)::saved
  type(ieee_flag_type)::flags(5)=[ieee_invalid,ieee_divide_by_zero,ieee_overflow,ieee_underflow,ieee_inexact]
  integer::route
  a=reshape([1._dp,1024._dp,1024.001_dp,2._dp],[2,2])
  b=check_symmetric(a,was_symmetric=symmetric)
  call require(symmetric.and.all(a==b),'dense relative tolerance preserves input')
  x=csr_from_dense(a)
  y=check_symmetric(x,raise_warning=.false.,was_symmetric=symmetric)
  call require(.not.symmetric,'sparse tolerance is strict absolute')
  b=y%to_dense()
  call require(b(1,2)==b(2,1),'sparse repair symmetric')
  x=csr_from_arrays(2,2,[1,4,7],[2,1,2,1,2,1],[1._dp,2._dp,3._dp,1._dp,5._dp,3._dp])
  y=check_symmetric(x,was_symmetric=symmetric)
  call require(symmetric.and.all(y%indices==x%indices).and.all(y%data==x%data),'symmetric raw duplicates retained')
  x%indices=[x%indices,1];x%data=[x%data,99._dp]
  y=check_symmetric(x,was_symmetric=symmetric)
  call require(symmetric.and.y%nnz()==6.and.size(y%data)==7,'unchanged CSR keeps inactive capacity')
  x%data(6)=1
  y=check_symmetric(x,raise_warning=.false.)
  b=y%to_dense()
  call require(all(b==reshape([2._dp,3._dp,3._dp,5._dp],[2,2])),'unsorted duplicate sparse average')
  c=csc_from_csr(x);d=check_symmetric(c,raise_warning=.false.);b=d%to_dense()
  call require(all(b==reshape([2._dp,3._dp,3._dp,5._dp],[2,2])),'CSC average')
  c=d;c%indices=[c%indices,1];c%data=[c%data,99._dp]
  d=check_symmetric(c,was_symmetric=symmetric)
  call require(symmetric.and.d%nnz()==4.and.size(d%data)==5,'unchanged CSC keeps inactive capacity')
  do route=1,3
    a=ieee_value(0._dp,ieee_positive_inf);a(1,2)=-a(1,2)
    x=csr_from_dense(a);c=csc_from_csr(x)
    call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
    call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
    call ieee_set_halting_mode(ieee_invalid,.true.)
    call ieee_get_halting_mode(flags,modes);call ieee_get_flag(flags,raised)
    select case(route)
    case(1)
      b=check_symmetric(a,raise_warning=.false.)
    case(2)
      y=check_symmetric(x,raise_warning=.false.)
    case(3)
      d=check_symmetric(c,raise_warning=.false.)
    end select
    call ieee_get_halting_mode(flags,after_modes);call ieee_get_flag(flags,after_flags)
    call require(all(modes.eqv.after_modes).and.all(raised.eqv.after_flags),'symmetry preserves IEEE flags and modes')
    call ieee_set_status(saved)
  enddo
  call require(ieee_is_nan(b(1,2)),'opposite infinities average to NaN')
  x%n_rows=100000;x%n_cols=100000
  deallocate(x%indptr,x%indices,x%data)
  allocate(x%indptr(100001),x%indices(1),x%data(1))
  x%indptr=2;x%indptr(1)=1;x%indices=[100000];x%data=[2._dp]
  y=check_symmetric(x,raise_warning=.false.)
  call require(y%nnz()==2.and.all(y%data==1),'large sparse repair avoids dense storage')
  call require(y%indices(1)==100000.and.y%indices(2)==1,'large transpose locations')
  print *,'symmetry dense/CSR/CSC, IEEE isolation and large sparse native passed'
end program
