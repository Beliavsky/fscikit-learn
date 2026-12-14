! SciPy linalg.svd(full_matrices=False) via existing namespaced LAPACK DGESDD.
! Original MIT adapter; LAPACK/OpenBLAS BSD notices retained in vendor/lapack-svd.
module sklearn_economy_svd
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::economy_svd_right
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
  subroutine economy_svd_right(a,s,vt,left_vectors)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable,intent(out)::s(:),vt(:,:)
    real(dp),allocatable,optional,intent(out)::left_vectors(:,:)
    real(dp),allocatable::copy(:,:),left(:,:),right(:,:),work(:)
    integer,allocatable::iwork(:)
    real(dp)::query(1)
    integer::m,n,r,leading,vt_leading,info,lwork
    type(ieee_status_type)::status
    m=size(a,1);n=size(a,2);r=min(m,n);leading=max(2,m);vt_leading=max(2,r)
    call require(r>0,'economy SVD input must be nonempty')
    call require(all(ieee_is_finite(a)),'economy SVD input must be finite')
    call require(r<=huge(r)/8,'economy SVD integer workspace exceeds range')
    call require(int(leading,int64)*max(2,n)<=huge(1),'economy SVD input panel exceeds range')
    call require(int(vt_leading,int64)*max(2,n)<=huge(1),'economy SVD right panel exceeds range')
    allocate(copy(leading,max(2,n)),s(r),left(leading,max(2,r)),right(vt_leading,max(2,n)),iwork(8*r))
    ! Padding protects legacy LAPACK zero-size scalar submatrix addresses.
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    copy=0;copy(1:m,1:n)=a
    call fsk_svd_dgesdd('S',m,n,copy,leading,s,left,leading,right,vt_leading,query,-1,iwork,info)
    call require(info==0.and.ieee_is_finite(query(1)),'economy SVD workspace query failed')
    call require(query(1)>=1.and.query(1)<real(huge(lwork),dp),'economy SVD workspace exceeds range')
    lwork=int(query(1));allocate(work(lwork));copy=0;copy(1:m,1:n)=a
    call fsk_svd_dgesdd('S',m,n,copy,leading,s,left,leading,right,vt_leading,work,lwork,iwork,info)
    call require(info==0,'economy SVD did not converge')
    vt=right(1:r,1:n)
    if(present(left_vectors))left_vectors=left(1:m,1:r)
    call ieee_set_status(status)
  end subroutine
end module
