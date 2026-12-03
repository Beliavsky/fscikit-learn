! sklearn 1.6.1 metrics/pairwise.py Euclidean composition (BSD-3-Clause).
! Existing sklearn/SciPy/NumPy/OpenBLAS notices apply to shared products/norms.
! Native typed adapters and IEEE preservation are original MIT contributions.
module sklearn_euclidean
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_kernel_dispatch,only:pairwise_kernels,kernel_dense_norm_squared
  use,intrinsic::iso_fortran_env,only:real32,int8,int16,int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::euclidean_distances
  type::input_view
    real(dp),pointer::dense(:,:)=>null()
    type(csr_matrix),pointer::sparse=>null()
    integer::n=0,p=0
  end type
  interface euclidean_distances
    module procedure euclidean_dd,euclidean_ss,euclidean_sd,euclidean_ds
  end interface
contains
  impure elemental real(dp) function hint_value(x)result(value)
    class(*),intent(in)::x
    select type(x)
    type is(real(dp));value=x
    type is(real(real32));value=real(x,dp)
    type is(integer);value=real(x,dp)
    type is(integer(int64));value=real(x,dp)
    type is(integer(int16));value=real(x,dp)
    type is(integer(int8));value=real(x,dp)
    type is(logical);value=real(merge(1,0,x),dp)
    class default
      value=0;call require(.false.,'Euclidean norm hints must be real numeric arrays')
    end select
  end function
  logical function ignored_hint(x)result(ignored)
    class(*),intent(in)::x
    ignored=.false.
    select type(x)
    type is(real(real32));ignored=.true.
    end select
  end function
  subroutine read_hint(x,n,values,active)
    class(*),optional,intent(in)::x(..)
    integer,intent(in)::n
    real(dp),allocatable,intent(out)::values(:)
    logical,intent(out)::active
    active=.false.;allocate(values(0))
    if(.not.present(x))return
    select rank(x)
    rank(1)
      call require(size(x)==n,'Euclidean norm hint length differs from samples')
      values=hint_value(x);active=.not.ignored_hint(x(1))
    rank(2)
      call require((size(x,1)==n.and.size(x,2)==1).or.(size(x,1)==1.and.size(x,2)==n), &
        'Euclidean norm hint must be a row or column of sample length')
      values=reshape(hint_value(x),[n]);active=.not.ignored_hint(x(1,1))
    rank default
      call require(.false.,'Euclidean norm hints require rank one or two')
    end select
    ! Even float32 hints ignored in arithmetic are validated by source.
    call require(all(ieee_is_finite(values)),'Euclidean norm hints must be finite')
  end subroutine
  subroutine check_input(x)
    type(input_view),intent(in)::x
    call require(x%n>0.and.x%p>0,'Euclidean inputs require samples and features')
    if(associated(x%dense))then
      call require(all(ieee_is_finite(x%dense)),'Euclidean inputs must be finite')
    else
      call x%sparse%validate()
      call require(all(ieee_is_finite(x%sparse%data)),'Euclidean CSR inputs must be finite')
    end if
  end subroutine
  function norms(x)result(values)
    type(input_view),intent(in)::x
    real(dp),allocatable::values(:)
    integer::i,k
    allocate(values(x%n));values=0
    do i=1,x%n
      if(associated(x%dense))then
        values(i)=kernel_dense_norm_squared(x%dense(i,:))
      else
        ! Source CSR row_norms squares raw entries; duplicates are not coalesced.
        do k=x%sparse%indptr(i),x%sparse%indptr(i+1)-1
          values(i)=values(i)+x%sparse%data(k)*x%sparse%data(k)
        end do
      end if
    end do
  end function
  function evaluate(a,b,squared,x_norm_squared,y_norm_squared)result(values)
    type(input_view),intent(in)::a,b
    logical,optional,intent(in)::squared
    class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..)
    real(dp),allocatable::values(:,:),nx(:),ny(:)
    logical::modes(size(ieee_all)),flags(size(ieee_all)),has_x,has_y,same,square
    integer::i,j
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call check_input(a);call check_input(b)
    call require(a%p==b%p,'Euclidean feature counts differ')
    square=.false.;if(present(squared))square=squared
    call read_hint(x_norm_squared,a%n,nx,has_x)
    call read_hint(y_norm_squared,b%n,ny,has_y)
    same=.false.
    if(associated(a%dense).and.associated(b%dense))same=associated(a%dense,b%dense)
    if(associated(a%sparse).and.associated(b%sparse))same=associated(a%sparse,b%sparse)
    if(.not.has_x)nx=norms(a)
    if(same)then
      ny=nx
    else if(.not.has_y)then
      ny=norms(b)
    end if
    if(associated(a%dense).and.associated(b%dense))then
      values=pairwise_kernels(a%dense,b%dense,metric='linear')
    else if(associated(a%sparse).and.associated(b%sparse))then
      values=pairwise_kernels(a%sparse,b%sparse,metric='linear')
    else if(associated(a%sparse))then
      values=pairwise_kernels(a%sparse,b%dense,metric='linear')
    else
      values=pairwise_kernels(a%dense,b%sparse,metric='linear')
    end if
    do j=1,b%n
      do i=1,a%n
        values(i,j)=((-2*values(i,j))+nx(i))+ny(j)
        if(.not.ieee_is_nan(values(i,j)))then
          ! NumPy maximum(distance, +0) also replaces a negative signed zero.
          if(values(i,j)<=0._dp)values(i,j)=0._dp
        end if
      end do
    end do
    if(same)then
      do i=1,a%n;values(i,i)=0;end do
    end if
    if(.not.square)values=sqrt(values)
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end function
  function euclidean_dd(x,y,squared,x_norm_squared,y_norm_squared)result(values)
    real(dp),target,intent(in)::x(:,:)
    real(dp),target,optional,intent(in)::y(:,:)
    logical,optional,intent(in)::squared
    class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a%dense=>x;a%n=size(x,1);a%p=size(x,2);b=a
    if(present(y))then
      b%dense=>y;b%n=size(y,1);b%p=size(y,2)
    end if
    values=evaluate(a,b,squared,x_norm_squared,y_norm_squared)
  end function
  function euclidean_ss(x,y,squared,x_norm_squared,y_norm_squared)result(values)
    type(csr_matrix),target,intent(in)::x
    type(csr_matrix),target,optional,intent(in)::y
    logical,optional,intent(in)::squared
    class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols;b=a
    if(present(y))then
      b%sparse=>y;b%n=y%n_rows;b%p=y%n_cols
    end if
    values=evaluate(a,b,squared,x_norm_squared,y_norm_squared)
  end function
  function euclidean_sd(x,y,squared,x_norm_squared,y_norm_squared)result(values)
    type(csr_matrix),target,intent(in)::x
    real(dp),target,intent(in)::y(:,:)
    logical,optional,intent(in)::squared
    class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a%sparse=>x;a%n=x%n_rows;a%p=x%n_cols
    b%dense=>y;b%n=size(y,1);b%p=size(y,2)
    values=evaluate(a,b,squared,x_norm_squared,y_norm_squared)
  end function
  function euclidean_ds(x,y,squared,x_norm_squared,y_norm_squared)result(values)
    real(dp),target,intent(in)::x(:,:)
    type(csr_matrix),target,intent(in)::y
    logical,optional,intent(in)::squared
    class(*),optional,intent(in)::x_norm_squared(..),y_norm_squared(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a%dense=>x;a%n=size(x,1);a%p=size(x,2)
    b%sparse=>y;b%n=y%n_rows;b%p=y%n_cols
    values=evaluate(a,b,squared,x_norm_squared,y_norm_squared)
  end function
end module
