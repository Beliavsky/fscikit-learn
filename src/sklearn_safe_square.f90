! safe_sqr: sklearn 1.6.1 utils/extmath.py (BSD-3-Clause).
! Typed owned/in-place adapters and defined modular integer arithmetic are MIT.
! See THIRD_PARTY_NOTICES.md and LICENSES/scikit-learn-COPYING.
module sklearn_safe_square
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::safe_sqr,safe_sqr_inplace
  interface safe_sqr
    module procedure owned_r64_1
    module procedure owned_r64_2
    module procedure owned_r32_1
    module procedure owned_r32_2
    module procedure owned_i8_1
    module procedure owned_i8_2
    module procedure owned_i16_1
    module procedure owned_i16_2
    module procedure owned_i32_1
    module procedure owned_i32_2
    module procedure owned_i64_1
    module procedure owned_i64_2
    module procedure owned_bool_1
    module procedure owned_bool_2
    module procedure owned_csr
    module procedure owned_csc
  end interface
  interface safe_sqr_inplace
    module procedure inplace_r64_1
    module procedure inplace_r64_2
    module procedure inplace_r32_1
    module procedure inplace_r32_2
    module procedure inplace_i8_1
    module procedure inplace_i8_2
    module procedure inplace_i16_1
    module procedure inplace_i16_2
    module procedure inplace_i32_1
    module procedure inplace_i32_2
    module procedure inplace_i64_1
    module procedure inplace_i64_2
    module procedure inplace_bool_1
    module procedure inplace_bool_2
    module procedure inplace_csr
    module procedure inplace_csc
  end interface
contains
  function owned_csc(x)result(y)
    type(csc_matrix),intent(in)::x
    type(csc_matrix)::y
    type(ieee_status_type)::status
    integer::active
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'safe_sqr requires nonempty samples and features')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    ! check_array validates the full data buffer before SciPy copy prunes it.
    call require(all(ieee_is_finite(x%data)),'safe_sqr requires finite input')
    active=x%nnz();y=x;y%indices=x%indices(:active);y%data=x%data(:active)
    call inplace_csc(y)
    call ieee_set_status(status)
  end function
  subroutine inplace_csc(x)
    type(csc_matrix),intent(inout)::x
    type(ieee_status_type)::status
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'safe_sqr requires nonempty samples and features')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(all(ieee_is_finite(x%data)),'safe_sqr requires finite input')
    ! copy=False squares every allocated slot, including inactive capacity.
    x%data=x%data*x%data
    call ieee_set_status(status)
  end subroutine
  elemental integer(int64) function square_bits(x,width)result(y)
    integer(int64),intent(in)::x
    integer,intent(in)::width
    integer(int64)::limb(0:3),carry,total,digit
    integer::i,j
    ! Base 2**16 convolution. Each partial sum fits in signed int64,
    ! including INT64_MIN; only the low width bits belong to the result.
    do i=0,3
      limb(i)=ibits(x,16*i,16)
    end do
    y=0;carry=0
    do i=0,(width-1)/16
      total=carry
      do j=0,i
        total=total+limb(j)*limb(i-j)
      end do
      digit=ibits(total,0,min(16,width-16*i))
      y=ior(y,shiftl(digit,16*i));carry=shiftr(total,16)
    end do
    if(width<64)then
      if(btest(y,width-1))y=y-shiftl(1_int64,width)
    end if
  end function
  function owned_r64_1(x)result(y)
    real(dp),intent(in)::x(:)
    real(dp),allocatable::y(:)
    y=x;call inplace_r64_1(y)
  end function
  subroutine inplace_r64_1(x)
    real(dp),intent(inout)::x(:)
    type(ieee_status_type)::status
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(all(ieee_is_finite(x)),'safe_sqr requires finite input')
    x=x*x
    call ieee_set_status(status)
  end subroutine
  function owned_r64_2(x)result(y)
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::y(:,:)
    y=x;call inplace_r64_2(y)
  end function
  subroutine inplace_r64_2(x)
    real(dp),intent(inout)::x(:,:)
    type(ieee_status_type)::status
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(all(ieee_is_finite(x)),'safe_sqr requires finite input')
    x=x*x
    call ieee_set_status(status)
  end subroutine
  function owned_r32_1(x)result(y)
    real(real32),intent(in)::x(:)
    real(real32),allocatable::y(:)
    y=x;call inplace_r32_1(y)
  end function
  subroutine inplace_r32_1(x)
    real(real32),intent(inout)::x(:)
    type(ieee_status_type)::status
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(all(ieee_is_finite(x)),'safe_sqr requires finite input')
    x=x*x
    call ieee_set_status(status)
  end subroutine
  function owned_r32_2(x)result(y)
    real(real32),intent(in)::x(:,:)
    real(real32),allocatable::y(:,:)
    y=x;call inplace_r32_2(y)
  end function
  subroutine inplace_r32_2(x)
    real(real32),intent(inout)::x(:,:)
    type(ieee_status_type)::status
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(all(ieee_is_finite(x)),'safe_sqr requires finite input')
    x=x*x
    call ieee_set_status(status)
  end subroutine
  function owned_i8_1(x)result(y)
    integer(int8),intent(in)::x(:)
    integer(int8),allocatable::y(:)
    y=x;call inplace_i8_1(y)
  end function
  subroutine inplace_i8_1(x)
    integer(int8),intent(inout)::x(:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    x=int(square_bits(int(x,int64),8),int8)
  end subroutine
  function owned_i8_2(x)result(y)
    integer(int8),intent(in)::x(:,:)
    integer(int8),allocatable::y(:,:)
    y=x;call inplace_i8_2(y)
  end function
  subroutine inplace_i8_2(x)
    integer(int8),intent(inout)::x(:,:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    x=int(square_bits(int(x,int64),8),int8)
  end subroutine
  function owned_i16_1(x)result(y)
    integer(int16),intent(in)::x(:)
    integer(int16),allocatable::y(:)
    y=x;call inplace_i16_1(y)
  end function
  subroutine inplace_i16_1(x)
    integer(int16),intent(inout)::x(:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    x=int(square_bits(int(x,int64),16),int16)
  end subroutine
  function owned_i16_2(x)result(y)
    integer(int16),intent(in)::x(:,:)
    integer(int16),allocatable::y(:,:)
    y=x;call inplace_i16_2(y)
  end function
  subroutine inplace_i16_2(x)
    integer(int16),intent(inout)::x(:,:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    x=int(square_bits(int(x,int64),16),int16)
  end subroutine
  function owned_i32_1(x)result(y)
    integer,intent(in)::x(:)
    integer,allocatable::y(:)
    y=x;call inplace_i32_1(y)
  end function
  subroutine inplace_i32_1(x)
    integer,intent(inout)::x(:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    x=int(square_bits(int(x,int64),32))
  end subroutine
  function owned_i32_2(x)result(y)
    integer,intent(in)::x(:,:)
    integer,allocatable::y(:,:)
    y=x;call inplace_i32_2(y)
  end function
  subroutine inplace_i32_2(x)
    integer,intent(inout)::x(:,:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    x=int(square_bits(int(x,int64),32))
  end subroutine
  function owned_i64_1(x)result(y)
    integer(int64),intent(in)::x(:)
    integer(int64),allocatable::y(:)
    y=x;call inplace_i64_1(y)
  end function
  subroutine inplace_i64_1(x)
    integer(int64),intent(inout)::x(:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    x=square_bits(x,64)
  end subroutine
  function owned_i64_2(x)result(y)
    integer(int64),intent(in)::x(:,:)
    integer(int64),allocatable::y(:,:)
    y=x;call inplace_i64_2(y)
  end function
  subroutine inplace_i64_2(x)
    integer(int64),intent(inout)::x(:,:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    x=square_bits(x,64)
  end subroutine
  function owned_bool_1(x)result(y)
    logical,intent(in)::x(:)
    integer(int8),allocatable::y(:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    allocate(y(size(x)));y=int(merge(1,0,x),int8)
  end function
  subroutine inplace_bool_1(x)
    logical,intent(inout)::x(:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    call require(.false.,'safe_sqr in-place logical output cannot cast int8 into logical')
  end subroutine
  function owned_bool_2(x)result(y)
    logical,intent(in)::x(:,:)
    integer(int8),allocatable::y(:,:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    allocate(y(size(x,1),size(x,2)));y=int(merge(1,0,x),int8)
  end function
  subroutine inplace_bool_2(x)
    logical,intent(inout)::x(:,:)
    call require(size(x,kind=int64)>0,'safe_sqr requires nonempty samples and features')
    call require(.false.,'safe_sqr in-place logical output cannot cast int8 into logical')
  end subroutine
  function owned_csr(x)result(y)
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::y
    y=x;call inplace_csr(y)
  end function
  subroutine inplace_csr(x)
    type(csr_matrix),intent(inout)::x
    type(ieee_status_type)::status
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'safe_sqr requires nonempty samples and features')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(all(ieee_is_finite(x%data)),'safe_sqr requires finite input')
    ! Never sort, coalesce duplicates, remove zeros or materialize implicit zeros.
    x%data=x%data*x%data
    call ieee_set_status(status)
  end subroutine
end module
