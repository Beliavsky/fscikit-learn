! sklearn 1.6.1 utils/extmath.py numeric array contracts (BSD-3-Clause).
! See THIRD_PARTY_NOTICES.md and LICENSES/scikit-learn-COPYING.
! Original native rank/dtype/storage adapters and IEEE-state handling are MIT.
module sklearn_numeric_extmath
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_fma,ieee_is_nan,ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::row_norms,squared_norm,softmax,softmax_inplace
  public::svd_flip,density
  interface density
    module procedure density_none,density_scalar,density_vector,density_matrix,density_tensor
  end interface
  interface row_norms
    module procedure dense_row_norms,sparse_row_norms
    module procedure csc_row_norms
  end interface
  interface squared_norm
    module procedure scalar_squared_norm,vector_squared_norm,matrix_squared_norm,tensor_squared_norm
  end interface
contains
  function csc_row_norms(x,squared)result(values)
    type(csc_matrix),intent(in)::x
    logical,optional,intent(in)::squared
    real(dp),allocatable::values(:)
    type(csr_matrix)::rows
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    ! Source converts CSC to CSR without merging duplicate coordinates.
    ! Stable conversion preserves the stored accumulation order per row.
    rows=csr_from_csc(x)
    values=sparse_row_norms(rows,squared)
    call ieee_set_status(status)
  end function
  real(dp) function decision_sign(values)result(value)
    real(dp),intent(in)::values(:)
    real(dp)::largest
    integer::i,pivot
    pivot=1;largest=-1
    do i=1,size(values)
      if(ieee_is_nan(values(i)))then
        value=ieee_value(0._dp,ieee_quiet_nan);return
      end if
      if(abs(values(i))>largest)then
        largest=abs(values(i));pivot=i
      end if
    end do
    value=0
    if(values(pivot)>0)value=1
    if(values(pivot)<0)value=-1
  end function
  subroutine svd_flip(u,v,u_based_decision)
    real(dp),optional,intent(inout)::u(:,:),v(:,:)
    logical,optional,intent(in)::u_based_decision
    real(dp),allocatable::signs(:)
    type(ieee_status_type)::status
    logical::based
    integer::j
    based=.true.;if(present(u_based_decision))based=u_based_decision
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    if(based)then
      call require(present(u),'svd_flip requires U for a U-based decision')
      call require(size(u,1)>0,'svd_flip cannot take argmax over an empty axis')
      allocate(signs(size(u,2)))
      do j=1,size(signs);signs(j)=decision_sign(u(:,j));end do
    else
      call require(present(v),'svd_flip requires V for a V-based decision')
      call require(size(v,2)>0,'svd_flip cannot take argmax over an empty axis')
      allocate(signs(size(v,1)))
      do j=1,size(signs);signs(j)=decision_sign(v(j,:));end do
    end if
    if(present(u))then
      call require(size(signs)==size(u,2).or.size(signs)==1,'svd_flip signs cannot broadcast into U')
      if(size(signs)==1)then
        u=u*signs(1)
      else
        do j=1,size(signs);u(:,j)=u(:,j)*signs(j);end do
      end if
    end if
    if(present(v))then
      call require(size(signs)==size(v,1).or.size(signs)==1,'svd_flip signs cannot broadcast into V')
      if(size(signs)==1)then
        v=v*signs(1)
      else
        do j=1,size(signs);v(j,:)=v(j,:)*signs(j);end do
      end if
    end if
    call ieee_set_status(status)
  end subroutine
  logical function nonzero(value)result(yes)
    class(*),intent(in)::value
    select type(value)
    type is(real(dp));yes=value/=0
    type is(real(real32));yes=value/=0
    type is(integer);yes=value/=0
    type is(integer(int8));yes=value/=0
    type is(integer(int16));yes=value/=0
    type is(integer(int64));yes=value/=0
    type is(logical);yes=value
    type is(complex(dp));yes=value/=(0._dp,0._dp)
    type is(complex(real32));yes=value/=(0._real32,0._real32)
    class default;yes=.false.;call require(.false.,'unsupported density dtype')
    end select
  end function
  real(dp) function density_none()result(value)
    value=0
  end function
  real(dp) function density_scalar(w)result(value)
    class(*),intent(in)::w
    type(ieee_status_type)::status
    integer(int64)::total
    select type(w)
    class is(csr_matrix)
      call w%validate();total=int(w%n_rows,int64)*w%n_cols
      call require(total>0,'density denominator is zero')
      call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
      value=real(w%nnz(),dp)/real(total,dp)
    class is(csc_matrix)
      call w%validate();total=int(w%n_rows,int64)*w%n_cols
      call require(total>0,'density denominator is zero')
      call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
      value=real(w%nnz(),dp)/real(total,dp)
    class default
      call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
      value=merge(1._dp,0._dp,nonzero(w))
    end select
    call ieee_set_status(status)
  end function
  real(dp) function density_vector(w)result(value)
    class(*),intent(in)::w(:)
    type(ieee_status_type)::status
    integer(int64)::count
    integer::i
    call require(size(w,kind=int64)>0,'density denominator is zero')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    count=0
    do i=1,size(w);if(nonzero(w(i)))count=count+1;end do
    value=real(count,dp)/real(size(w,kind=int64),dp)
    call ieee_set_status(status)
  end function
  real(dp) function density_matrix(w)result(value)
    class(*),intent(in)::w(:,:)
    type(ieee_status_type)::status
    integer(int64)::count
    integer::i,j
    call require(size(w,kind=int64)>0,'density denominator is zero')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    count=0
    do j=1,size(w,2)
      do i=1,size(w,1);if(nonzero(w(i,j)))count=count+1;end do
    end do
    value=real(count,dp)/real(size(w,kind=int64),dp)
    call ieee_set_status(status)
  end function
  real(dp) function density_tensor(w)result(value)
    class(*),intent(in)::w(:,:,:)
    type(ieee_status_type)::status
    integer(int64)::count
    integer::i,j,k
    call require(size(w,kind=int64)>0,'density denominator is zero')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    count=0
    do k=1,size(w,3)
      do j=1,size(w,2)
        do i=1,size(w,1);if(nonzero(w(i,j,k)))count=count+1;end do
      end do
    end do
    value=real(count,dp)/real(size(w,kind=int64),dp)
    call ieee_set_status(status)
  end function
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
