! sklearn 1.6.1 LinearRegression / SciPy 1.15.3 linalg.lstsq DGELSD contract.
! Original MIT storage/IEEE adapter; LAPACK BSD source retained in lapack-svd.
module sklearn_ols_lstsq
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::ols_lstsq
 interface
  subroutine fsk_svd_dgelsd(m,n,nrhs,a,lda,b,ldb,s,rcond,rank,work,lwork,iwork,info)
   import dp
   integer,intent(in)::m,n,nrhs,lda,ldb,lwork
   real(dp),intent(inout)::a(lda,*),b(ldb,*)
   real(dp),intent(out)::s(*),work(*)
   real(dp),intent(in)::rcond
   integer,intent(out)::rank,iwork(*),info
  end subroutine
 end interface
contains
 subroutine ols_lstsq(x,y,coefficients,singular,rank)
  real(dp),intent(in)::x(:,:),y(:,:)
  real(dp),allocatable,intent(out)::coefficients(:,:),singular(:)
  integer,intent(out)::rank
  real(dp),allocatable::a(:,:),b(:,:),work(:)
  integer,allocatable::iwork(:)
  real(dp)::query(1),rcond
  integer::m,n,t,r,lda,ldb,lwork,info,integer_query(1)
  type(ieee_status_type)::status
  m=size(x,1);n=size(x,2);t=size(y,2);r=min(m,n)
  call require(r>0.and.t>0.and.size(y,1)==m,'OLS least squares requires compatible nonempty panels')
  call require(all(ieee_is_finite(x)).and.all(ieee_is_finite(y)),'OLS least squares inputs must be finite')
  call require(max(m,n,t)<huge(1),'OLS least squares panel exceeds integer range')
  lda=max(2,m+1);ldb=max(2,max(m,n)+1)
  call require(int(lda,int64)*max(2,n+1)<huge(1),'OLS least squares design exceeds index range')
  call require(int(ldb,int64)*max(2,t+1)<huge(1),'OLS least squares targets exceed index range')
  allocate(a(lda,max(2,n+1)),b(ldb,max(2,t+1)),singular(r))
  a=0;b=0;a(1:m,1:n)=x;b(1:m,1:t)=y
  rcond=real(max(m,n),dp)*epsilon(1._dp)
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call fsk_svd_dgelsd(m,n,t,a,lda,b,ldb,singular,rcond,rank,query,-1,integer_query,info)
  call require(info==0.and.ieee_is_finite(query(1)),'OLS GELSD workspace query failed')
  call require(query(1)>=1.and.query(1)<real(huge(lwork),dp).and.integer_query(1)>0,'OLS GELSD workspace exceeds range')
  lwork=int(query(1));allocate(work(lwork),iwork(integer_query(1)))
  a=0;b=0;a(1:m,1:n)=x;b(1:m,1:t)=y
  call fsk_svd_dgelsd(m,n,t,a,lda,b,ldb,singular,rcond,rank,work,lwork,iwork,info)
  coefficients=transpose(b(1:n,1:t))
  call ieee_set_status(status)
  call require(info==0,'OLS GELSD least squares did not converge')
  call require(all(ieee_is_finite(coefficients)).and.all(ieee_is_finite(singular)),'OLS GELSD returned nonfinite solution')
 end subroutine
end module
