! Typed LAPACK symmetric indefinite solve/condition adapter (MIT).
! Namespaced upstream LAPACK/BLAS routines retain vendor BSD attribution.
module sklearn_symmetric_solve
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  implicit none
  private
  public::symmetric_step
  interface
    subroutine fsk_sym_dsytrf(uplo,n,a,lda,ipiv,work,lwork,info)
      import dp
      character,intent(in)::uplo
      integer,intent(in)::n,lda,lwork
      real(dp),intent(inout)::a(lda,*)
      integer,intent(out)::ipiv(*),info
      real(dp),intent(out)::work(*)
    end subroutine
    subroutine fsk_sym_dsytrs(uplo,n,nrhs,a,lda,ipiv,b,ldb,info)
      import dp
      character,intent(in)::uplo
      integer,intent(in)::n,nrhs,lda,ldb,ipiv(*)
      real(dp),intent(in)::a(lda,*)
      real(dp),intent(inout)::b(ldb,*)
      integer,intent(out)::info
    end subroutine
    subroutine fsk_sym_dsycon(uplo,n,a,lda,ipiv,anorm,rcond,work,iwork,info)
      import dp
      character,intent(in)::uplo
      integer,intent(in)::n,lda,ipiv(*)
      real(dp),intent(in)::a(lda,*),anorm
      real(dp),intent(out)::rcond,work(*)
      integer,intent(out)::iwork(*),info
    end subroutine
    function fsk_sym_dlamch(kind)result(value)
      import dp
      character,intent(in)::kind
      real(dp)::value
    end function
  end interface
contains
  subroutine symmetric_step(h,g,step,rcond,ok)
    real(dp),intent(in)::h(:,:),g(:)
    real(dp),intent(out)::step(:),rcond
    logical,intent(out)::ok
    real(dp),allocatable::factor(:,:),work(:),rhs(:,:)
    integer,allocatable::pivots(:),iwork(:)
    real(dp)::query(1),anorm,total
    integer::n,info,lwork,i,j
    n=size(g);call require(all(shape(h)==[n,n]).and.size(step)==n,'symmetric solve shape mismatch')
    call require(n>0.and.int(n,int64)*n<=huge(n),'symmetric solve exceeds matrix capacity')
    allocate(factor(n,n),pivots(n),iwork(n),rhs(n,1));factor=h;rhs(:,1)=-g
    step=0;rcond=0;ok=.false.;anorm=0
    ! DLANGE('1')'s column accumulation, including NaN propagation.
    do j=1,n
      total=0
      do i=1,n
        total=total+abs(h(i,j))
      end do
      if(anorm<total.or.ieee_is_nan(total))anorm=total
    end do
    call fsk_sym_dsytrf('U',n,factor,n,pivots,query,-1,info)
    if(info/=0)return
    call require(query(1)<=real(huge(n),dp),'symmetric factor workspace exceeds capacity')
    lwork=max(2*n,int(query(1)));allocate(work(lwork))
    call fsk_sym_dsytrf('U',n,factor,n,pivots,work,lwork,info)
    if(info/=0)return
    call fsk_sym_dsytrs('U',n,1,factor,n,pivots,rhs,n,info)
    if(info/=0)return
    call fsk_sym_dsycon('U',n,factor,n,pivots,anorm,rcond,work,iwork,info)
    if(info/=0.or.rcond<fsk_sym_dlamch('E'))return
    step=rhs(:,1);ok=.true.
  end subroutine
end module
