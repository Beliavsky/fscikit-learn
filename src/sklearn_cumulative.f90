! sklearn 1.6.1 utils/extmath.py stable_cumsum (BSD-3-Clause).
! NumPy pairwise reduction helper retains its existing upstream notices.
! Native rank, dtype, warning-flag and IEEE adapters are MIT contributions.
module sklearn_cumulative
  use sklearn_common,only:dp,require
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  use,intrinsic::iso_fortran_env,only:int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::stable_cumsum
  interface stable_cumsum
    module procedure cumulative_scalar,cumulative_vector,cumulative_flat,cumulative_matrix
  end interface
contains
  real(dp) function numeric(value)result(out)
    class(*),intent(in)::value
    select type(value)
    type is(real(dp));out=value
    type is(real(real32));out=real(value,dp)
    type is(integer);out=real(value,dp)
    type is(integer(int64));out=real(value,dp)
    type is(logical);out=merge(1._dp,0._dp,value)
    class default;out=0;call require(.false.,'unsupported stable_cumsum dtype')
    end select
  end function
  real(dp) function buffered_sum(values)result(total)
    real(dp),intent(in)::values(:)
    integer::first,last
    ! NumPy 2.2.6 default reduction buffer; each partial uses pairwise_sum.
    total=0
    do first=1,size(values),8192
      last=first+min(8192,size(values)-first+1)-1
      total=total+numpy_sum(values(first:last))
    end do
  end function
  real(dp) function matrix_sum(values)result(total)
    real(dp),intent(in)::values(:,:)
    real(dp)::buffer(8192)
    integer::i,j,used
    ! Sum without an axis traverses Fortran-contiguous storage order.
    total=0;used=0
    do j=1,size(values,2)
      do i=1,size(values,1)
        used=used+1;buffer(used)=values(i,j)
        if(used==size(buffer))then
          total=total+numpy_sum(buffer);used=0
        end if
      end do
    end do
    if(used>0)total=total+numpy_sum(buffer(:used))
  end function
  logical function close(actual,expected,rtol,atol)result(yes)
    real(dp),intent(in)::actual,expected,rtol,atol
    ! NumPy isclose(equal_nan=True), including signed/nonfinite tolerances.
    yes=(actual==expected).or.(ieee_is_nan(actual).and.ieee_is_nan(expected))
    if(ieee_is_finite(expected))yes=yes.or.abs(actual-expected)<=atol+rtol*abs(expected)
  end function
  subroutine vector_core(values,out,rtol,atol,unstable)
    real(dp),intent(in)::values(:)
    real(dp),allocatable,intent(out)::out(:)
    real(dp),optional,intent(in)::rtol,atol
    logical,optional,intent(out)::unstable
    real(dp)::relative,absolute
    integer::i
    relative=1.e-5_dp;absolute=1.e-8_dp
    if(present(rtol))relative=rtol
    if(present(atol))absolute=atol
    call require(size(values)>0,'stable_cumsum cannot take the last element of an empty axis')
    allocate(out(size(values)));out(1)=values(1)
    do i=2,size(values);out(i)=out(i-1)+values(i);end do
    if(present(unstable))unstable=.not.close(out(size(out)),buffered_sum(values),relative,absolute)
  end subroutine
  subroutine cumulative_scalar(x,out,axis,rtol,atol,unstable)
    class(*),intent(in)::x
    real(dp),allocatable,intent(out)::out(:)
    integer,optional,intent(in)::axis
    real(dp),optional,intent(in)::rtol,atol
    logical,optional,intent(out)::unstable
    type(ieee_status_type)::status
    if(present(axis))call require(axis==0.or.axis==-1,'stable_cumsum axis out of bounds')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call vector_core([numeric(x)],out,rtol,atol,unstable)
    call ieee_set_status(status)
  end subroutine
  subroutine cumulative_vector(x,out,axis,rtol,atol,unstable)
    class(*),intent(in)::x(:)
    real(dp),allocatable,intent(out)::out(:)
    integer,optional,intent(in)::axis
    real(dp),optional,intent(in)::rtol,atol
    logical,optional,intent(out)::unstable
    real(dp),allocatable::values(:)
    type(ieee_status_type)::status
    integer::i
    if(present(axis))call require(axis==0.or.axis==-1,'stable_cumsum axis out of bounds')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    allocate(values(size(x)))
    do i=1,size(x);values(i)=numeric(x(i));end do
    call vector_core(values,out,rtol,atol,unstable)
    call ieee_set_status(status)
  end subroutine
  subroutine cumulative_flat(x,out,rtol,atol,unstable)
    class(*),intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::out(:)
    real(dp),optional,intent(in)::rtol,atol
    logical,optional,intent(out)::unstable
    real(dp),allocatable::values(:,:)
    real(dp)::relative,absolute
    type(ieee_status_type)::status
    integer::i,j,k
    call require(size(x,kind=int64)>0,'stable_cumsum cannot take the last element of an empty axis')
    call require(size(x,kind=int64)<=huge(0),'stable_cumsum result exceeds native index range')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    relative=1.e-5_dp;absolute=1.e-8_dp
    if(present(rtol))relative=rtol
    if(present(atol))absolute=atol
    allocate(out(size(x)),values(size(x,1),size(x,2)));k=0
    do i=1,size(x,1)
      do j=1,size(x,2)
        values(i,j)=numeric(x(i,j));k=k+1
        if(k==1)then
          out(k)=values(i,j)
        else
          out(k)=out(k-1)+values(i,j)
        end if
      end do
    end do
    if(present(unstable))unstable=.not.close(out(size(out)),matrix_sum(values),relative,absolute)
    call ieee_set_status(status)
  end subroutine
  subroutine cumulative_matrix(x,out,axis,rtol,atol,unstable)
    class(*),intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::out(:,:)
    integer,intent(in)::axis
    real(dp),optional,intent(in)::rtol,atol
    logical,optional,intent(out)::unstable
    real(dp),allocatable::values(:,:)
    real(dp)::relative,absolute,expected
    type(ieee_status_type)::status
    integer::i,j,dimension
    logical::bad
    call require(axis>=-2.and.axis<=1,'stable_cumsum axis out of bounds')
    dimension=axis;if(dimension<0)dimension=dimension+2
    call require(size(x,dimension+1)>0,'stable_cumsum cannot take the last element of an empty axis')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    relative=1.e-5_dp;absolute=1.e-8_dp
    if(present(rtol))relative=rtol
    if(present(atol))absolute=atol
    allocate(values(size(x,1),size(x,2)),out(size(x,1),size(x,2)))
    do j=1,size(x,2)
      do i=1,size(x,1);values(i,j)=numeric(x(i,j));end do
    end do
    bad=.false.
    if(dimension==0)then
      do j=1,size(x,2)
        out(1,j)=values(1,j)
        do i=2,size(x,1);out(i,j)=out(i-1,j)+values(i,j);end do
        if(present(unstable))bad=bad.or..not.close(out(size(x,1),j),buffered_sum(values(:,j)),relative,absolute)
      end do
    else
      do i=1,size(x,1)
        out(i,1)=values(i,1)
        do j=2,size(x,2);out(i,j)=out(i,j-1)+values(i,j);end do
        if(present(unstable))then
          expected=0
          if(size(x,1)==1)then
            expected=buffered_sum(values(i,:))
          else
            do j=1,size(x,2);expected=expected+values(i,j);end do
          end if
          bad=bad.or..not.close(out(i,size(x,2)),expected,relative,absolute)
        end if
      end do
    end if
    if(present(unstable))unstable=bad
    call ieee_set_status(status)
  end subroutine
end module
