! SciPy 1.15.3 economy DGESDD convention; typed adapter is original MIT.
! LAPACK and OpenBLAS BSD sources/notices remain in vendor/lapack-svd.
module sklearn_bayesian_svd
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::bayesian_economy_svd
 interface
  subroutine fsk_svd_scipy_dgesdd(jobz,m,n,a,lda,s,u,ldu,vt,ldvt,work,lwork,iwork,info)
   import dp
   character,intent(in)::jobz
   integer,intent(in)::m,n,lda,ldu,ldvt,lwork
   real(dp),intent(inout)::a(lda,*)
   real(dp),intent(out)::s(*),u(ldu,*),vt(ldvt,*),work(*)
   integer,intent(out)::iwork(*),info
  end subroutine
 end interface
contains
 subroutine bayesian_economy_svd(x,s,u,vt)
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable,intent(out)::s(:),u(:,:),vt(:,:)
  real(dp),allocatable::a(:,:),left(:,:),right(:,:),work(:)
  integer,allocatable::iwork(:)
  real(dp)::query(1)
  integer::m,n,r,lda,ldv,info,lwork
  type(ieee_status_type)::status
  m=size(x,1);n=size(x,2);r=min(m,n);lda=max(2,m);ldv=max(2,r)
  call require(r>0.and.all(ieee_is_finite(x)),'Bayesian SVD requires finite nonempty input')
  call require(r<=huge(r)/8,'Bayesian SVD integer workspace exceeds range')
  call require(int(lda,int64)*max(2,n)<huge(1),'Bayesian SVD input panel exceeds range')
  call require(int(ldv,int64)*max(2,n)<huge(1),'Bayesian SVD right panel exceeds range')
  allocate(a(lda,max(2,n)),s(r),left(lda,max(2,r)),right(ldv,max(2,n)),iwork(8*r))
  a=0;a(1:m,1:n)=x
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call fsk_svd_scipy_dgesdd('S',m,n,a,lda,s,left,lda,right,ldv,query,-1,iwork,info)
  call require(info==0.and.ieee_is_finite(query(1)),'Bayesian SVD workspace query failed')
  call require(query(1)>=1.and.query(1)<real(huge(lwork),dp),'Bayesian SVD workspace exceeds range')
  lwork=int(query(1));allocate(work(lwork));a=0;a(1:m,1:n)=x
  call fsk_svd_scipy_dgesdd('S',m,n,a,lda,s,left,lda,right,ldv,work,lwork,iwork,info)
  u=left(1:m,1:r);vt=right(1:r,1:n)
  call ieee_set_status(status)
  call require(info==0,'Bayesian SVD did not converge')
 end subroutine
end module
