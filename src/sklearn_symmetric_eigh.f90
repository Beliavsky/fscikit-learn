! SciPy linalg.eigh default EVR driver through namespaced LAPACK DSYEVR.
! Original MIT adapter; retained LAPACK BSD sources and provenance in vendor/lapack-svd.
module sklearn_symmetric_eigh
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::symmetric_eigh
  interface
    subroutine fsk_svd_dsyevr(jobz,range,uplo,n,a,lda,vl,vu,il,iu,abstol,m,w,z,ldz,isuppz,work,lwork,iwork,liwork,info)
      import dp
      character,intent(in)::jobz,range,uplo
      integer,intent(in)::n,lda,il,iu,ldz,lwork,liwork
      real(dp),intent(inout)::a(lda,*)
      real(dp),intent(in)::vl,vu,abstol
      integer,intent(out)::m,isuppz(*),iwork(*),info
      real(dp),intent(out)::w(*),z(ldz,*),work(*)
    end subroutine
  end interface
contains
  subroutine symmetric_eigh(a,values,vectors)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable,intent(out)::values(:),vectors(:,:)
    real(dp),allocatable::copy(:,:),q(:,:),work(:)
    integer,allocatable::support(:),iwork(:)
    real(dp)::query(1)
    integer::iquery(1),n,leading,m,lwork,liwork,info
    type(ieee_status_type)::saved
    n=size(a,1);leading=max(2,n)
    call require(n>0.and.size(a,2)==n,'symmetric eigh input must be a nonempty square matrix')
    call require(all(ieee_is_finite(a)),'symmetric eigh input must be finite')
    call require(n<=huge(n)/26.and.int(leading,int64)*max(2,n)<=huge(n),'symmetric eigh dimensions exceed native capacity')
    allocate(copy(leading,max(2,n)),q(leading,max(2,n)),values(n),support(2*n))
    call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
    copy=0;copy(:n,:n)=a
    call fsk_svd_dsyevr('V','A','L',n,copy,leading,0._dp,0._dp,0,0,0._dp,m,values,q,leading,support,query,-1,iquery,-1,info)
    call require(info==0.and.ieee_is_finite(query(1)),'symmetric eigh workspace query failed')
    call require(query(1)>=1.and.query(1)<real(huge(n),dp).and.iquery(1)>0,'symmetric eigh workspace exceeds capacity')
    lwork=int(query(1));liwork=iquery(1);allocate(work(lwork),iwork(liwork))
    copy=0;copy(:n,:n)=a
    call fsk_svd_dsyevr('V','A','L',n,copy,leading,0._dp,0._dp,0,0,0._dp,m,values,q,leading,support,work,lwork,iwork,liwork,info)
    call require(info==0.and.m==n,'symmetric eigh failed to find the complete spectrum')
    vectors=q(:n,:n)
    call ieee_set_status(saved)
  end subroutine
end module
