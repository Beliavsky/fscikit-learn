! scipy 1.15.3 linalg.pinvh EV-driver convention (BSD-3-Clause).
! Typed LAPACK storage, workspace and IEEE adapter is original MIT.
module sklearn_ard_pinvh
 use sklearn_common,only:dp,require
 use sklearn_ols_prediction,only:ols_prediction_product
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::ard_hermitian_inverse
 interface
  subroutine fsk_svd_ard_dsyev(jobz,uplo,n,a,lda,w,work,lwork,info)
   import dp
   character,intent(in)::jobz,uplo
   integer,intent(in)::n,lda,lwork
   real(dp),intent(inout)::a(lda,*)
   real(dp),intent(out)::w(*),work(*)
   integer,intent(out)::info
  end subroutine
 end interface
contains
 function ard_hermitian_inverse(a)result(b)
  real(dp),intent(in)::a(:,:)
  real(dp)::b(size(a,1),size(a,1))
  real(dp),allocatable::vectors(:,:),values(:),work(:),retained(:,:),reciprocal(:)
  logical,allocatable::keep(:)
  real(dp)::query(1),cut
  integer::n,leading,lwork,info,j,k
  type(ieee_status_type)::saved
  n=size(a,1);leading=max(2,n);b=0
  call require(size(a,2)==n,'ARD posterior precision must be square')
  call require(all(ieee_is_finite(a)),'ARD posterior precision must be finite')
  if(n==0)return
  call require(int(leading,int64)*max(2,n)<huge(n),'ARD precision panel exceeds native capacity')
  allocate(vectors(leading,max(2,n)),values(n))
  vectors=0;vectors(:n,:n)=a
  call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
  call fsk_svd_ard_dsyev('V','L',n,vectors,leading,values,query,-1,info)
  call require(info==0.and.ieee_is_finite(query(1)),'ARD pinvh workspace query failed')
  call require(query(1)>=1.and.query(1)<real(huge(lwork),dp),'ARD pinvh workspace exceeds native capacity')
  lwork=int(query(1));allocate(work(lwork));vectors=0;vectors(:n,:n)=a
  call fsk_svd_ard_dsyev('V','L',n,vectors,leading,values,work,lwork,info)
  call require(info==0,'ARD pinvh eigensolver failed')
  cut=maxval(abs(values))*(n*epsilon(1._dp));keep=abs(values)>cut;k=count(keep)
  allocate(retained(n,k));reciprocal=1/pack(values,keep);k=0
  do j=1,n
   if(.not.keep(j))cycle
   k=k+1;retained(:,k)=vectors(:n,j)
  enddo
  b=ols_prediction_product(retained*spread(reciprocal,1,n),retained)
  call ieee_set_status(saved)
 end function
end module
