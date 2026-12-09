! NumPy RandomState.multivariate_normal covariance factor convention.
! Original adapter MIT; namespaced LAPACK DGESDD retains vendor BSD notices.
module sklearn_mixture_svd
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::covariance_sample_factor
  interface
    subroutine fsk_svd_dgesdd(jobz,m,n,a,lda,s,u,ldu,vt,ldvt,work,lwork,iwork,info)
      import dp
      character,intent(in)::jobz
      integer,intent(in)::m,n,lda,ldu,ldvt,lwork
      real(dp),intent(inout)::a(lda,*)
      real(dp),intent(out)::s(*),u(ldu,*),vt(ldvt,*),work(*)
      integer,intent(out)::iwork(*),info
    end subroutine
  end interface
contains
  subroutine covariance_sample_factor(covariance,factor)
    real(dp),intent(in)::covariance(:,:)
    real(dp),intent(out)::factor(:,:)
    real(dp),allocatable::a(:,:),s(:),u(:,:),vt(:,:),work(:)
    real(dp)::query(1)
    integer,allocatable::iwork(:)
    integer::p,info,lwork
    type(ieee_status_type)::status
    p=size(covariance,1)
    call require(p>0.and.size(covariance,2)==p,'mixture covariance must be nonempty and square')
    call require(all(shape(factor)==[p,p]),'mixture covariance factor shape mismatch')
    call require(all(ieee_is_finite(covariance)),'mixture covariance factor requires finite entries')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    ! DGESDD's scalar right vector is +1. Its classic zero-size DLASET call
    ! nevertheless forms A(2,1), which a bounds-checked scalar array rejects.
    if(p==1)then
      factor(1,1)=sqrt(abs(covariance(1,1)))
      call ieee_set_status(status)
      return
    endif
    allocate(a(p,p),s(p),u(p,p),vt(p,p),iwork(8*p));a=covariance
    call fsk_svd_dgesdd('A',p,p,a,p,s,u,p,vt,p,query,-1,iwork,info)
    call require(info==0.and.ieee_is_finite(query(1)),'mixture covariance SVD workspace query failed')
    call require(query(1)>=1.and.query(1)<real(huge(lwork),dp),'mixture covariance SVD workspace exceeds integer range')
    lwork=int(query(1));allocate(work(lwork));a=covariance
    call fsk_svd_dgesdd('A',p,p,a,p,s,u,p,vt,p,work,lwork,iwork,info)
    call require(info==0,'mixture covariance SVD did not converge')
    factor=spread(sqrt(s),2,p)*vt
    call ieee_set_status(status)
  end subroutine
end module
