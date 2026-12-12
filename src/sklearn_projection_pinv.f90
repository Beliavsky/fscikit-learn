! SciPy 1.15.3 linalg.pinv / sklearn 1.6.1 random_projection.py (BSD-3-Clause).
! Economy DGESDD uses the existing namespaced LAPACK vendor; see THIRD_PARTY_NOTICES.md.
! Internal adapter, not a new public estimator or facade algorithm.
module sklearn_projection_pinv
 use sklearn_common,only:dp,require
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::projection_pseudoinverse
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
 function projection_pseudoinverse(a)result(inverse)
  real(dp),intent(in)::a(:,:)
  real(dp),allocatable::inverse(:,:),copy(:,:),s(:),left(:,:),vt(:,:),work(:)
  integer,allocatable::iwork(:)
  real(dp)::query(1),cutoff
  integer::m,n,r,leading,vt_leading,info,lwork,rank,j
  type(ieee_status_type)::status
  call require(all(ieee_is_finite(a)),'projection pseudoinverse requires finite components')
  m=size(a,1);n=size(a,2);r=min(m,n)
  allocate(inverse(n,m));inverse=0
  if(r==0)return
  call require(r<=huge(r)/8,'projection SVD integer workspace exceeds range')
  leading=max(2,m);vt_leading=max(2,r)
  ! Padding keeps LAPACK's zero-size scalar submatrix addresses in bounds.
  allocate(copy(leading,max(2,n)),s(r),left(leading,max(2,r)),vt(vt_leading,max(2,n)),iwork(8*r))
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  copy=0;copy(1:m,1:n)=a
  call fsk_svd_dgesdd('S',m,n,copy,leading,s,left,leading,vt,vt_leading,query,-1,iwork,info)
  call require(info==0.and.ieee_is_finite(query(1)),'projection SVD workspace query failed')
  call require(query(1)>=1.and.query(1)<real(huge(lwork),dp),'projection SVD workspace exceeds integer range')
  lwork=int(query(1));allocate(work(lwork));copy=0;copy(1:m,1:n)=a
  call fsk_svd_dgesdd('S',m,n,copy,leading,s,left,leading,vt,vt_leading,work,lwork,iwork,info)
  call require(info==0,'projection SVD did not converge')
  cutoff=maxval(s)*(max(m,n)*epsilon(1._dp));rank=count(s>cutoff)
  do j=1,rank
   left(1:m,j)=left(1:m,j)/s(j)
  end do
  if(rank>0)inverse=transpose(matmul(left(1:m,1:rank),vt(1:rank,1:n)))
  call ieee_set_status(status)
 end function
end module
