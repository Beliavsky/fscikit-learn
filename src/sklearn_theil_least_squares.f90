! sklearn 1.6.1 linear_model/_theil_sen.py _lstsq; SciPy 1.15.3 DGELSS defaults.
! Original MIT storage/IEEE adapter; retained LAPACK BSD dependency supplies GELSS.
module sklearn_theil_least_squares
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::theil_lstsq,theil_vector_norm
 interface
  function fsk_svd_theil_dnrm2(n,x,incx)result(value)
   import dp
   integer,intent(in)::n,incx
   real(dp),intent(in)::x(*)
   real(dp)::value
  end function
  subroutine fsk_svd_dgelss(m,n,nrhs,a,lda,b,ldb,s,rcond,rank,work,lwork,info)
   import dp
   integer,intent(in)::m,n,nrhs,lda,ldb,lwork
   real(dp),intent(inout)::a(lda,*),b(ldb,*)
   real(dp),intent(out)::s(*),work(*)
   real(dp),intent(in)::rcond
   integer,intent(out)::rank,info
  end subroutine
 end interface
contains
 real(dp)function theil_vector_norm(x)result(value)
  real(dp),intent(in)::x(:)
  value=fsk_svd_theil_dnrm2(size(x),x,1)
 end function
 subroutine theil_lstsq(x,y,indices,fit_intercept,weights)
  real(dp),intent(in)::x(:,:),y(:)
  integer,intent(in)::indices(:,:)
  logical,intent(in)::fit_intercept
  real(dp),allocatable,intent(out)::weights(:,:)
  real(dp),allocatable::a(:,:),b(:,:),s(:),work(:)
  integer::m,n,r,lda,ldb,lwork,info,rank,i,first
  integer(int64)::work_size
  type(ieee_status_type)::status
  m=size(indices,2);n=size(x,2)+merge(1,0,fit_intercept);r=min(m,n)
  call require(m>0.and.n>0.and.size(indices,1)>0,'TheilSen least squares requires nonempty panels')
  call require(all(indices>=1).and.all(indices<=size(x,1)),'TheilSen least squares row index out of bounds')
  call require(size(y)==size(x,1),'TheilSen least squares target size mismatch')
  ! Use the SciPy F2PY default, not an optimal-workspace query: GELSS paths
  ! depend on LWORK, including underdetermined and rank-deficient solves.
  work_size=3_int64*r+max(2_int64*r,int(max(m,n),int64),1_int64)
  call require(work_size<int(huge(lwork),int64),'TheilSen least squares workspace exceeds integer range')
  call require(m<huge(m).and.n<huge(n),'TheilSen least squares panel exceeds integer range')
  lda=max(2,m+1);ldb=max(2,max(m,n)+1);lwork=int(work_size)
  allocate(a(lda,max(2,n+1)),b(ldb,2),s(max(2,r)),work(lwork),weights(size(indices,1),n))
  first=merge(2,1,fit_intercept);info=0
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  do i=1,size(indices,1)
   a=0;a(1:m,1:n)=1;a(1:m,first:n)=x(indices(i,:),:)
   b=0;b(1:m,1)=y(indices(i,:))
   call fsk_svd_dgelss(m,n,1,a,lda,b,ldb,s,-1._dp,rank,work,lwork,info)
   if(info/=0)exit
   weights(i,:)=b(1:n,1)
  end do
  call ieee_set_status(status)
  call require(info==0,'TheilSen GELSS least squares did not converge')
  call require(all(ieee_is_finite(weights)),'TheilSen GELSS returned nonfinite coefficients')
 end subroutine
end module
