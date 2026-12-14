! SciPy linalg.qr(mode='economic') through namespaced LAPACK QR routines.
! Original MIT adapter; upstream BSD notices retained in vendor/lapack-svd.
module sklearn_economy_qr
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::economy_qr_basis
 interface
  subroutine fsk_svd_dgeqrf(m,n,a,lda,tau,work,lwork,info)
   import dp
   integer,intent(in)::m,n,lda,lwork
   real(dp),intent(inout)::a(lda,*)
   real(dp),intent(out)::tau(*),work(*)
   integer,intent(out)::info
  end subroutine
  subroutine fsk_svd_dorgqr(m,n,k,a,lda,tau,work,lwork,info)
   import dp
   integer,intent(in)::m,n,k,lda,lwork
   real(dp),intent(inout)::a(lda,*)
   real(dp),intent(in)::tau(*)
   real(dp),intent(out)::work(*)
   integer,intent(out)::info
  end subroutine
 end interface
contains
 function economy_qr_basis(a)result(q)
  real(dp),intent(in)::a(:,:)
  real(dp),allocatable::q(:,:),panel(:,:),tau(:),work(:)
  real(dp)::query(1)
  integer::m,n,r,leading,lwork,info
  type(ieee_status_type)::status
  m=size(a,1);n=size(a,2);r=min(m,n);leading=max(2,m)
  call require(all(ieee_is_finite(a)),'economy QR input must be finite')
  allocate(q(m,r));if(r==0)return
  call require(int(leading,int64)*max(2,n)<=huge(0),'economy QR panel exceeds range')
  allocate(panel(leading,max(2,n)),tau(r));panel=0;panel(1:m,1:n)=a
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call fsk_svd_dgeqrf(m,n,panel,leading,tau,query,-1,info)
  call require(info==0.and.ieee_is_finite(query(1)),'economy QR workspace query failed')
  call require(query(1)>=1.and.query(1)<real(huge(lwork),dp),'economy QR workspace exceeds range')
  lwork=int(query(1));allocate(work(lwork))
  call fsk_svd_dgeqrf(m,n,panel,leading,tau,work,lwork,info)
  call require(info==0,'economy QR factorization failed')
  call fsk_svd_dorgqr(m,r,r,panel,leading,tau,query,-1,info)
  call require(info==0.and.ieee_is_finite(query(1)),'economy Q workspace query failed')
  call require(query(1)>=1.and.query(1)<real(huge(lwork),dp),'economy Q workspace exceeds range')
  lwork=int(query(1));deallocate(work);allocate(work(lwork))
  call fsk_svd_dorgqr(m,r,r,panel,leading,tau,work,lwork,info)
  call require(info==0,'economy Q generation failed')
  q=panel(1:m,1:r);call ieee_set_status(status)
 end function
end module
