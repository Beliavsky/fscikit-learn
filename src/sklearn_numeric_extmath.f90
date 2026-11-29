! sklearn 1.6.1 utils/extmath.py norm/softmax contracts (BSD-3-Clause).
! See THIRD_PARTY_NOTICES.md and LICENSES/scikit-learn-COPYING.
! Original real64 rank/storage adapters and IEEE-state handling are MIT.
module sklearn_numeric_extmath
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  use,intrinsic::ieee_arithmetic,only:ieee_fma,ieee_is_nan,ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::row_norms,squared_norm,softmax,softmax_inplace
  interface row_norms
    module procedure dense_row_norms,sparse_row_norms
  end interface
  interface squared_norm
    module procedure scalar_squared_norm,vector_squared_norm,matrix_squared_norm,tensor_squared_norm
  end interface
contains
  real(dp) function scalar_squared_norm(x)result(value)
    real(dp),intent(in)::x
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    value=x*x
    call ieee_set_status(status)
  end function
  real(dp) function vector_squared_norm(x)result(value)
    real(dp),intent(in)::x(:)
    type(ieee_status_type)::status
    integer::i
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    value=0
    do i=1,size(x);value=ieee_fma(x(i),x(i),value);end do
    call ieee_set_status(status)
  end function
  real(dp) function matrix_squared_norm(x)result(value)
    real(dp),intent(in)::x(:,:)
    type(ieee_status_type)::status
    integer::i,j
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    value=0
    ! ravel(order='K') follows native Fortran array storage order.
    do j=1,size(x,2)
      do i=1,size(x,1);value=ieee_fma(x(i,j),x(i,j),value);end do
    end do
    call ieee_set_status(status)
  end function
  real(dp) function tensor_squared_norm(x)result(value)
    real(dp),intent(in)::x(:,:,:)
    type(ieee_status_type)::status
    integer::i,j,k
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    value=0
    do k=1,size(x,3)
      do j=1,size(x,2)
        do i=1,size(x,1);value=ieee_fma(x(i,j,k),x(i,j,k),value);end do
      end do
    end do
    call ieee_set_status(status)
  end function
  function dense_row_norms(x,squared)result(values)
    real(dp),intent(in)::x(:,:)
    logical,optional,intent(in)::squared
    real(dp),allocatable::values(:)
    type(ieee_status_type)::status
    integer::i,j
    logical::square
    square=.false.;if(present(squared))square=squared
    allocate(values(size(x,1)));values=0
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    do j=1,size(x,2)
      do i=1,size(x,1);values(i)=values(i)+x(i,j)*x(i,j);end do
    end do
    if(.not.square)values=sqrt(values)
    call ieee_set_status(status)
  end function
  function sparse_row_norms(x,squared)result(values)
    type(csr_matrix),intent(in)::x
    logical,optional,intent(in)::squared
    real(dp),allocatable::values(:)
    type(ieee_status_type)::status
    integer::i,j
    logical::square
    call x%validate();square=.false.;if(present(squared))square=squared
    allocate(values(x%n_rows));values=0
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    do i=1,x%n_rows
      ! Source csr_row_norms squares stored entries without coalescing duplicates.
      do j=x%indptr(i),x%indptr(i+1)-1;values(i)=values(i)+x%data(j)*x%data(j);end do
    end do
    if(.not.square)values=sqrt(values)
    call ieee_set_status(status)
  end function
  function softmax(x)result(out)
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::out(:,:)
    out=x;call softmax_inplace(out)
  end function
  subroutine softmax_inplace(x)
    real(dp),intent(inout)::x(:,:)
    type(ieee_status_type)::status
    real(dp)::maximum,total
    integer::i
    call require(size(x,2)>0,'softmax requires at least one column')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    do i=1,size(x,1)
      if(any(ieee_is_nan(x(i,:))))then
        x(i,:)=ieee_value(0._dp,ieee_quiet_nan);cycle
      end if
      maximum=maxval(x(i,:));x(i,:)=exp(x(i,:)-maximum)
      total=numpy_sum(x(i,:));x(i,:)=x(i,:)/total
    end do
    call ieee_set_status(status)
  end subroutine
end module
