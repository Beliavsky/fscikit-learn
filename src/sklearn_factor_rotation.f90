! sklearn 1.6.1 decomposition/_factor_analysis.py _ortho_rotation (BSD).
! Internal typed adapter and diagnostics are original MIT code.
module sklearn_factor_rotation
  use sklearn_common,only:dp,require
  use sklearn_economy_svd,only:economy_svd_right
  use,intrinsic::iso_c_binding,only:c_double
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::factor_ortho_rotation
  interface
    function factor_c_pow(x,y)bind(C,name='pow')result(value)
      import c_double
      real(c_double),value::x,y
      real(c_double)::value
    end function
  end interface
contains
  subroutine factor_ortho_rotation(loadings,method,components,rotation,iterations,converged,tol,max_iter)
    real(dp),intent(in)::loadings(:,:)
    character(*),intent(in)::method
    real(dp),allocatable,intent(out)::components(:,:),rotation(:,:)
    integer,intent(out)::iterations
    logical,intent(out)::converged
    real(dp),optional,intent(in)::tol
    integer,optional,intent(in)::max_iter
    real(dp),allocatable::rotated(:,:),tmp(:,:),cube(:,:),matrix(:,:),u(:,:),vt(:,:),s(:)
    real(dp)::previous,current,tolerance
    integer::p,k,it,j,i,limit
    type(ieee_status_type)::status
    p=size(loadings,1);k=size(loadings,2)
    call require(p>0,'factor rotation requires loading rows')
    call require(all(ieee_is_finite(loadings)),'factor rotation requires finite loadings')
    call require(method=='varimax'.or.method=='quartimax','unsupported factor rotation')
    limit=100;if(present(max_iter))limit=max_iter
    tolerance=1.e-6_dp;if(present(tol))tolerance=tol
    call require(limit>=0,'factor rotation max_iter must be nonnegative')
    call require(ieee_is_finite(tolerance).and.tolerance>=0,'factor rotation tol must be finite and nonnegative')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    allocate(rotation(k,k),tmp(p,k),cube(p,k));rotation=0
    do j=1,k
      rotation(j,j)=1
    end do
    previous=0;iterations=0;converged=.false.
    do it=1,limit
      rotated=matmul(loadings,rotation);tmp=0
      if(method=='varimax')tmp=rotated*spread(sum(rotated**2,dim=1)/p,1,p)
      ! NumPy's float64 power ufunc follows libm pow for the cubic term;
      ! reassociating it into two multiplies can change scalar zero gradients.
      do j=1,k
        do i=1,p
          cube(i,j)=factor_c_pow(rotated(i,j),3._dp)
        end do
      end do
      matrix=matmul(transpose(loadings),cube-tmp)
      if(k>0)call economy_svd_right(matrix,s,vt,u)
      if(k>0)rotation=matmul(u,vt)
      current=0;if(k>0)current=sum(s)
      iterations=it
      if(previous/=0)then
        if(current<previous*(1+tolerance))then
          converged=.true.;exit
        end if
      end if
      previous=current
    end do
    components=transpose(matmul(loadings,rotation))
    call ieee_set_status(status)
  end subroutine
end module
