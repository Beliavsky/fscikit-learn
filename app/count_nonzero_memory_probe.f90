program count_nonzero_memory_probe
  use sklearn_sparse_counts,only:count_nonzero
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  integer,parameter::nr=100000,nc=100000000
  integer::i
  integer,allocatable::ptr(:),cols(:)
  real(dp),allocatable::data(:),weights(:)
  complex(dp),allocatable::cw(:)
  class(*),allocatable::scalar,rows(:)
  type(csr_matrix)::x
  allocate(ptr(nr+1),cols(3*nr),data(3*nr),weights(nr),cw(nr))
  do i=1,nr
    ptr(i)=3*i-2;cols(3*i-2:3*i)=[1,nc,1]
  end do
  ptr(nr+1)=3*nr+1;data=0
  data(2:3*nr:3)=ieee_value(0._dp,ieee_quiet_nan);data(3:3*nr:3)=ieee_value(0._dp,ieee_positive_inf)
  x=csr_from_arrays(nr,nc,ptr,cols,data)
  call count_nonzero(x,scalar)
  select type(scalar)
  type is(integer(int64));call require(scalar==3*nr,'large total stored count')
  class default;error stop 'large total dtype'
  end select
  call count_nonzero(x,rows,axis=1)
  select type(rows)
  type is(integer(int64));call require(size(rows)==nr.and.all(rows==3),'large row counts')
  class default;error stop 'large row dtype'
  end select
  weights=2;call count_nonzero(x,scalar,weights)
  select type(scalar)
  type is(real(dp));call require(scalar==6*nr,'large weighted total')
  class default;error stop 'large weighted total dtype'
  end select
  call count_nonzero(x,rows,axis=1,sample_weight=weights)
  select type(rows)
  type is(real(dp));call require(all(rows==6),'large weighted rows')
  class default;error stop 'large weighted row dtype'
  end select
  cw=cmplx(1._dp,2._dp,kind=dp);call count_nonzero(x,scalar,cw)
  select type(scalar)
  type is(complex(dp));call require(scalar==cmplx(real(3*nr,dp),real(6*nr,dp),dp),'large complex dot')
  class default;error stop 'large complex total dtype'
  end select
  call count_nonzero(x,rows,axis=1,sample_weight=cw)
  select type(rows)
  type is(complex(dp));call require(all(rows==cmplx(3._dp,6._dp,dp)),'large complex rows')
  class default;error stop 'large complex row dtype'
  end select
  call require(all(x%indptr==ptr).and.all(x%indices==cols),'large immutable metadata')
  call require(all(transfer(x%data,[0_int64])==transfer(data,[0_int64])),'large immutable data bits')
  print *,'large count nonzero: PASS',nr,nc,3*nr
end program
