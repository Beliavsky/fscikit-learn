! Dense LU action for SciPy-style normal shift-invert ARPACK.
! Original typed integration: MIT. Existing LU and ARPACK kernels retain notices.
module sklearn_shift_invert
  use sklearn_common,only:dp,require,check_x
  use sklearn_arpack,only:symmetric_arpack
  use sklearn_logdet_core,only:factor_logdet
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::dense_shift_invert
contains
  subroutine dense_shift_invert(a,k,initial,sigma,tol,values,vectors,info,factor_info,max_iter)
    real(dp),intent(in)::a(:,:),initial(:),sigma,tol
    integer,intent(in)::k
    integer,optional,intent(in)::max_iter
    real(dp),allocatable,intent(out)::values(:),vectors(:,:)
    integer,intent(out)::info,factor_info
    real(dp),allocatable::shifted(:,:),lu(:,:)
    integer,allocatable::pivots(:)
    integer::n,j,sign_det
    real(dp)::logabsdet
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    call check_x(a);n=size(a,1)
    call require(size(a,2)==n.and.size(initial)==n,'shift-invert dimensions mismatch')
    call require(k>0.and.k<n,'shift-invert requires 0 < k < dimension')
    call require(ieee_is_finite(sigma).and.ieee_is_finite(tol).and.tol>=0,'invalid shift-invert controls')
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.);call ieee_set_flag(ieee_all,.false.)
    shifted=a
    do j=1,n
      shifted(j,j)=shifted(j,j)-sigma
    end do
    call factor_logdet(shifted,lu,pivots,factor_info,sign_det,logabsdet)
    if(factor_info/=0.or..not.all(ieee_is_finite(lu)))then
      if(factor_info==0)factor_info=-1
      info=-10000-abs(factor_info);allocate(values(0),vectors(n,0))
    else
      call symmetric_arpack(n,k,solve,initial,values,vectors,tol,info,sigma=sigma,max_iter=max_iter)
    end if
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  contains
    subroutine solve(input,output)
      real(dp),intent(in)::input(:)
      real(dp),intent(out)::output(:)
      real(dp)::temp
      integer::i,p
      output=input
      do i=1,n
        p=pivots(i)
        if(p/=i)then
          temp=output(i);output(i)=output(p);output(p)=temp
        end if
      end do
      do i=1,n
        output(i)=output(i)-dot_product(lu(i,:i-1),output(:i-1))
      end do
      do i=n,1,-1
        output(i)=(output(i)-dot_product(lu(i,i+1:),output(i+1:)))/lu(i,i)
      end do
    end subroutine
  end subroutine
end module
