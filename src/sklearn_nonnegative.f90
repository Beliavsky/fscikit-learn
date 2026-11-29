! make_nonnegative: sklearn 1.6.1 utils/extmath.py (BSD-3-Clause).
! Typed rank/promotion adapters, IEEE isolation and owned output are MIT.
module sklearn_nonnegative
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_libsvm_sparse,only:svm_sorted
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::make_nonnegative
  interface make_nonnegative
    module procedure scalar_r64
    module procedure scalar_r32
    module procedure scalar_i32
    module procedure scalar_i64
    module procedure scalar_bool
    module procedure scalar_i8
    module procedure scalar_i16
    module procedure scalar_c128
    module procedure scalar_c64
    module procedure vector,matrix,tensor,sparse
  end interface
contains
  integer function type_id(x)result(tag)
    class(*),intent(in)::x
    select type(x)
    type is(real(dp));tag=0
    type is(real(real32));tag=1
    type is(integer);tag=2
    type is(integer(int64));tag=3
    type is(logical);tag=4
    type is(integer(int8));tag=5
    type is(integer(int16));tag=6
    type is(complex(dp));tag=7
    type is(complex(real32));tag=8
    class default;tag=-1;call require(.false.,'unsupported make_nonnegative dtype')
    end select
  end function
  integer function promoted(a,b)result(tag)
    integer,intent(in)::a,b
    integer,parameter::ibits(0:8)=[0,0,32,64,0,8,16,0,0],rbits(0:8)=[64,32,0,0,0,0,0,64,32]
    integer::i,r
    i=max(ibits(a),ibits(b));r=max(rbits(a),rbits(b))
    if(r>0)then
      if(i>=32)r=64
      if(a>=7.or.b>=7)then
        tag=8;if(r==64)tag=7
      else
        tag=1;if(r==64)tag=0
      end if
    else
      select case(i)
      case(0);tag=4
      case(8);tag=5
      case(16);tag=6
      case(32);tag=2
      case(64);tag=3
      end select
    end if
  end function
  elemental integer(int64) function add_bits(a,b,width)result(y)
    integer(int64),intent(in)::a,b
    integer,intent(in)::width
    integer(int64)::total,carry
    integer::i,bits
    y=0;carry=0
    do i=0,(width-1)/16
      bits=min(16,width-16*i)
      total=ibits(a,16*i,bits)+ibits(b,16*i,bits)+carry
      y=ior(y,shiftl(ibits(total,0,bits),16*i));carry=shiftr(total,bits)
    end do
    if(width<64)then
      if(btest(y,width-1))y=y-shiftl(1_int64,width)
    end if
  end function
  elemental function as_r64(x)result(y)
    class(*),intent(in)::x
    real(dp)::y
    select type(x)
    type is(real(dp));y=real(x,kind=dp)
    type is(real(real32));y=real(x,kind=dp)
    type is(integer);y=real(x,kind=dp)
    type is(integer(int64));y=real(x,kind=dp)
    type is(logical);y=merge(1,0,x)
    type is(integer(int8));y=real(x,kind=dp)
    type is(integer(int16));y=real(x,kind=dp)
    type is(complex(dp));y=real(x,kind=dp)
    type is(complex(real32));y=real(x,kind=dp)
    class default
      y=0
    end select
  end function
  elemental function as_r32(x)result(y)
    class(*),intent(in)::x
    real(real32)::y
    select type(x)
    type is(real(dp));y=real(x,kind=real32)
    type is(real(real32));y=real(x,kind=real32)
    type is(integer);y=real(x,kind=real32)
    type is(integer(int64));y=real(x,kind=real32)
    type is(logical);y=merge(1,0,x)
    type is(integer(int8));y=real(x,kind=real32)
    type is(integer(int16));y=real(x,kind=real32)
    type is(complex(dp));y=real(x,kind=real32)
    type is(complex(real32));y=real(x,kind=real32)
    class default
      y=0
    end select
  end function
  elemental function as_i32(x)result(y)
    class(*),intent(in)::x
    integer::y
    select type(x)
    type is(real(dp));y=int(x,kind=kind(0))
    type is(real(real32));y=int(x,kind=kind(0))
    type is(integer);y=int(x,kind=kind(0))
    type is(integer(int64));y=int(x,kind=kind(0))
    type is(logical);y=merge(1,0,x)
    type is(integer(int8));y=int(x,kind=kind(0))
    type is(integer(int16));y=int(x,kind=kind(0))
    type is(complex(dp));y=int(x,kind=kind(0))
    type is(complex(real32));y=int(x,kind=kind(0))
    class default
      y=0
    end select
  end function
  elemental function as_i64(x)result(y)
    class(*),intent(in)::x
    integer(int64)::y
    select type(x)
    type is(real(dp));y=int(x,kind=int64)
    type is(real(real32));y=int(x,kind=int64)
    type is(integer);y=int(x,kind=int64)
    type is(integer(int64));y=int(x,kind=int64)
    type is(logical);y=merge(1,0,x)
    type is(integer(int8));y=int(x,kind=int64)
    type is(integer(int16));y=int(x,kind=int64)
    type is(complex(dp));y=int(x,kind=int64)
    type is(complex(real32));y=int(x,kind=int64)
    class default
      y=0
    end select
  end function
  elemental function as_bool(x)result(y)
    class(*),intent(in)::x
    logical::y
    select type(x)
    type is(real(dp));y=x/=0
    type is(real(real32));y=x/=0
    type is(integer);y=x/=0
    type is(integer(int64));y=x/=0
    type is(logical);y=x
    type is(integer(int8));y=x/=0
    type is(integer(int16));y=x/=0
    type is(complex(dp));y=x/=0
    type is(complex(real32));y=x/=0
    class default
      y=.false.
    end select
  end function
  elemental function as_i8(x)result(y)
    class(*),intent(in)::x
    integer(int8)::y
    select type(x)
    type is(real(dp));y=int(x,kind=int8)
    type is(real(real32));y=int(x,kind=int8)
    type is(integer);y=int(x,kind=int8)
    type is(integer(int64));y=int(x,kind=int8)
    type is(logical);y=merge(1,0,x)
    type is(integer(int8));y=int(x,kind=int8)
    type is(integer(int16));y=int(x,kind=int8)
    type is(complex(dp));y=int(x,kind=int8)
    type is(complex(real32));y=int(x,kind=int8)
    class default
      y=0
    end select
  end function
  elemental function as_i16(x)result(y)
    class(*),intent(in)::x
    integer(int16)::y
    select type(x)
    type is(real(dp));y=int(x,kind=int16)
    type is(real(real32));y=int(x,kind=int16)
    type is(integer);y=int(x,kind=int16)
    type is(integer(int64));y=int(x,kind=int16)
    type is(logical);y=merge(1,0,x)
    type is(integer(int8));y=int(x,kind=int16)
    type is(integer(int16));y=int(x,kind=int16)
    type is(complex(dp));y=int(x,kind=int16)
    type is(complex(real32));y=int(x,kind=int16)
    class default
      y=0
    end select
  end function
  elemental function as_c128(x)result(y)
    class(*),intent(in)::x
    complex(dp)::y
    select type(x)
    type is(real(dp));y=cmplx(x,kind=dp)
    type is(real(real32));y=cmplx(x,kind=dp)
    type is(integer);y=cmplx(x,kind=dp)
    type is(integer(int64));y=cmplx(x,kind=dp)
    type is(logical);y=cmplx(merge(1,0,x),kind=dp)
    type is(integer(int8));y=cmplx(x,kind=dp)
    type is(integer(int16));y=cmplx(x,kind=dp)
    type is(complex(dp));y=cmplx(x,kind=dp)
    type is(complex(real32));y=cmplx(x,kind=dp)
    class default
      y=0
    end select
  end function
  elemental function as_c64(x)result(y)
    class(*),intent(in)::x
    complex(real32)::y
    select type(x)
    type is(real(dp));y=cmplx(x,kind=real32)
    type is(real(real32));y=cmplx(x,kind=real32)
    type is(integer);y=cmplx(x,kind=real32)
    type is(integer(int64));y=cmplx(x,kind=real32)
    type is(logical);y=cmplx(merge(1,0,x),kind=real32)
    type is(integer(int8));y=cmplx(x,kind=real32)
    type is(integer(int16));y=cmplx(x,kind=real32)
    type is(complex(dp));y=cmplx(x,kind=real32)
    type is(complex(real32));y=cmplx(x,kind=real32)
    class default
      y=0
    end select
  end function
  elemental logical function less_c128(a,b)result(yes)
    complex(dp),intent(in)::a,b
    yes=real(a,dp)<real(b,dp).or.(real(a,dp)==real(b,dp).and.aimag(a)<aimag(b))
  end function
  elemental logical function less_c64(a,b)result(yes)
    complex(real32),intent(in)::a,b
    yes=real(a,real32)<real(b,real32).or.(real(a,real32)==real(b,real32).and.aimag(a)<aimag(b))
  end function
  function core(x,min_value,shifted,compare_only)result(y)
    class(*),intent(in)::x(:)
    class(*),intent(in),optional::min_value
    logical,intent(out)::shifted
    logical,intent(in)::compare_only
    class(*),allocatable::y(:),minimum
    type(ieee_status_type)::status
    integer::tag,j,input_tag,threshold_tag
    logical::comparison_fallback
    call require(size(x,kind=int64)>0,'make_nonnegative cannot reduce an empty array')
    call require(size(x,kind=int64)<huge(0),'make_nonnegative exceeds native index range')
    tag=type_id(x(1));input_tag=tag;comparison_fallback=.false.
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    select type(x)
    type is(real(dp))
      if(any(ieee_is_nan(x)))then
        do j=1,size(x)
          if(ieee_is_nan(x(j)))exit
        end do
        allocate(minimum,source=x(j))
      else
        allocate(minimum,source=minval(x))
      end if
    type is(real(real32))
      if(any(ieee_is_nan(x)))then
        do j=1,size(x)
          if(ieee_is_nan(x(j)))exit
        end do
        allocate(minimum,source=x(j))
      else
        allocate(minimum,source=minval(x))
      end if
    type is(integer)
      allocate(minimum,source=minval(x))
    type is(integer(int64))
      allocate(minimum,source=minval(x))
    type is(logical)
      allocate(minimum,source=all(x))
    type is(integer(int8))
      allocate(minimum,source=minval(x))
    type is(integer(int16))
      allocate(minimum,source=minval(x))
    type is(complex(dp))
      block
        complex(dp)::value
        value=x(1)
        do j=2,size(x)
          if(ieee_is_nan(real(value)).or.ieee_is_nan(aimag(value)))exit
          if(ieee_is_nan(real(x(j))).or.ieee_is_nan(aimag(x(j))).or.less_c128(x(j),value))value=x(j)
        end do
        allocate(minimum,source=value)
      end block
    type is(complex(real32))
      block
        complex(real32)::value
        value=x(1)
        do j=2,size(x)
          if(ieee_is_nan(real(value)).or.ieee_is_nan(aimag(value)))exit
          if(ieee_is_nan(real(x(j))).or.ieee_is_nan(aimag(x(j))).or.less_c64(x(j),value))value=x(j)
        end do
        allocate(minimum,source=value)
      end block
    end select
    if(present(min_value))then
      threshold_tag=type_id(min_value);tag=promoted(tag,threshold_tag)
      ! Scalar rich comparisons use the ufunc fallback when complex64 cannot
      ! safely receive the other real/integer operand. That path rejects any
      ! NaN component, unlike NumPy complex scalar lexicographic comparison.
      comparison_fallback=(input_tag==8.and.any(threshold_tag==[0,2,3])).or. &
        (threshold_tag==8.and.any(input_tag==[0,2,3])).or.(input_tag==4.and.threshold_tag>=7)
    end if
    select case(tag)
    case(0);block
      real(dp)::m,v,d
      m=as_r64(minimum)
      v=0
      if(present(min_value))v=as_r64(min_value)
      shifted=m<v
      if(.not.shifted.or.compare_only)then
        y=x
      else
        d=v-m
        allocate(real(dp)::y(size(x)))
        select type(y)
        type is(real(dp))
          y=as_r64(x)+d
        end select
      end if
    end block
    case(1);block
      real(real32)::m,v,d
      m=as_r32(minimum)
      v=0
      if(present(min_value))v=as_r32(min_value)
      shifted=m<v
      if(.not.shifted.or.compare_only)then
        y=x
      else
        d=v-m
        allocate(real(real32)::y(size(x)))
        select type(y)
        type is(real(real32))
          y=as_r32(x)+d
        end select
      end if
    end block
    case(2);block
      integer::m,v,d
      integer(int64)::delta
      m=as_i32(minimum)
      v=0
      if(present(min_value))v=as_i32(min_value)
      shifted=m<v
      if(.not.shifted.or.compare_only)then
        y=x
      else
        delta=add_bits(int(v,int64),add_bits(not(int(m,int64)),1_int64,32),32)
        allocate(integer::y(size(x)))
        select type(y)
        type is(integer)
          y=int(add_bits(as_i64(x),delta,32),kind=kind(m))
        end select
      end if
    end block
    case(3);block
      integer(int64)::m,v,d
      integer(int64)::delta
      m=as_i64(minimum)
      v=0
      if(present(min_value))v=as_i64(min_value)
      shifted=m<v
      if(.not.shifted.or.compare_only)then
        y=x
      else
        delta=add_bits(int(v,int64),add_bits(not(int(m,int64)),1_int64,64),64)
        allocate(integer(int64)::y(size(x)))
        select type(y)
        type is(integer(int64))
          y=int(add_bits(as_i64(x),delta,64),kind=kind(m))
        end select
      end if
    end block
    case(4);block
      logical::m,v,d
      m=as_bool(minimum)
      v=.false.
      if(present(min_value))v=as_bool(min_value)
      shifted=(.not.m).and.v
      if(.not.shifted.or.compare_only)then
        y=x
      else
        call require(.false.,'make_nonnegative cannot subtract logical scalars')
      end if
    end block
    case(5);block
      integer(int8)::m,v,d
      integer(int64)::delta
      m=as_i8(minimum)
      v=0
      if(present(min_value))v=as_i8(min_value)
      shifted=m<v
      if(.not.shifted.or.compare_only)then
        y=x
      else
        delta=add_bits(int(v,int64),add_bits(not(int(m,int64)),1_int64,8),8)
        allocate(integer(int8)::y(size(x)))
        select type(y)
        type is(integer(int8))
          y=int(add_bits(as_i64(x),delta,8),kind=kind(m))
        end select
      end if
    end block
    case(6);block
      integer(int16)::m,v,d
      integer(int64)::delta
      m=as_i16(minimum)
      v=0
      if(present(min_value))v=as_i16(min_value)
      shifted=m<v
      if(.not.shifted.or.compare_only)then
        y=x
      else
        delta=add_bits(int(v,int64),add_bits(not(int(m,int64)),1_int64,16),16)
        allocate(integer(int16)::y(size(x)))
        select type(y)
        type is(integer(int16))
          y=int(add_bits(as_i64(x),delta,16),kind=kind(m))
        end select
      end if
    end block
    case(7);block
      complex(dp)::m,v,d
      m=as_c128(minimum)
      v=0
      if(present(min_value))v=as_c128(min_value)
      shifted=less_c128(m,v)
      if(comparison_fallback)then
        if(ieee_is_nan(real(m)).or.ieee_is_nan(aimag(m)).or. &
          ieee_is_nan(real(v)).or.ieee_is_nan(aimag(v)))shifted=.false.
      end if
      if(.not.shifted.or.compare_only)then
        y=x
      else
        d=v-m
        allocate(complex(dp)::y(size(x)))
        select type(y)
        type is(complex(dp))
          y=as_c128(x)+d
        end select
      end if
    end block
    case(8);block
      complex(real32)::m,v,d
      m=as_c64(minimum)
      v=0
      if(present(min_value))v=as_c64(min_value)
      shifted=less_c64(m,v)
      if(comparison_fallback)then
        if(ieee_is_nan(real(m)).or.ieee_is_nan(aimag(m)).or. &
          ieee_is_nan(real(v)).or.ieee_is_nan(aimag(v)))shifted=.false.
      end if
      if(.not.shifted.or.compare_only)then
        y=x
      else
        d=v-m
        allocate(complex(real32)::y(size(x)))
        select type(y)
        type is(complex(real32))
          y=as_c64(x)+d
        end select
      end if
    end block
    end select
    call ieee_set_status(status)
  end function
  subroutine scalar_r64(x,y,min_value)
    real(dp),intent(in)::x
    class(*),intent(in),optional::min_value
    class(*),allocatable,intent(out)::y
    class(*),allocatable::flat(:),out(:)
    logical::shifted
    allocate(flat,source=[x])
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y,source=out(1))
    type is(real(real32));allocate(y,source=out(1))
    type is(integer);allocate(y,source=out(1))
    type is(integer(int64));allocate(y,source=out(1))
    type is(logical);allocate(y,source=out(1))
    type is(integer(int8));allocate(y,source=out(1))
    type is(integer(int16));allocate(y,source=out(1))
    type is(complex(dp));allocate(y,source=out(1))
    type is(complex(real32));allocate(y,source=out(1))
    end select
  end subroutine
  subroutine scalar_r32(x,y,min_value)
    real(real32),intent(in)::x
    class(*),intent(in),optional::min_value
    class(*),allocatable,intent(out)::y
    class(*),allocatable::flat(:),out(:)
    logical::shifted
    allocate(flat,source=[x])
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y,source=out(1))
    type is(real(real32));allocate(y,source=out(1))
    type is(integer);allocate(y,source=out(1))
    type is(integer(int64));allocate(y,source=out(1))
    type is(logical);allocate(y,source=out(1))
    type is(integer(int8));allocate(y,source=out(1))
    type is(integer(int16));allocate(y,source=out(1))
    type is(complex(dp));allocate(y,source=out(1))
    type is(complex(real32));allocate(y,source=out(1))
    end select
  end subroutine
  subroutine scalar_i32(x,y,min_value)
    integer,intent(in)::x
    class(*),intent(in),optional::min_value
    class(*),allocatable,intent(out)::y
    class(*),allocatable::flat(:),out(:)
    logical::shifted
    allocate(flat,source=[x])
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y,source=out(1))
    type is(real(real32));allocate(y,source=out(1))
    type is(integer);allocate(y,source=out(1))
    type is(integer(int64));allocate(y,source=out(1))
    type is(logical);allocate(y,source=out(1))
    type is(integer(int8));allocate(y,source=out(1))
    type is(integer(int16));allocate(y,source=out(1))
    type is(complex(dp));allocate(y,source=out(1))
    type is(complex(real32));allocate(y,source=out(1))
    end select
  end subroutine
  subroutine scalar_i64(x,y,min_value)
    integer(int64),intent(in)::x
    class(*),intent(in),optional::min_value
    class(*),allocatable,intent(out)::y
    class(*),allocatable::flat(:),out(:)
    logical::shifted
    allocate(flat,source=[x])
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y,source=out(1))
    type is(real(real32));allocate(y,source=out(1))
    type is(integer);allocate(y,source=out(1))
    type is(integer(int64));allocate(y,source=out(1))
    type is(logical);allocate(y,source=out(1))
    type is(integer(int8));allocate(y,source=out(1))
    type is(integer(int16));allocate(y,source=out(1))
    type is(complex(dp));allocate(y,source=out(1))
    type is(complex(real32));allocate(y,source=out(1))
    end select
  end subroutine
  subroutine scalar_bool(x,y,min_value)
    logical,intent(in)::x
    class(*),intent(in),optional::min_value
    class(*),allocatable,intent(out)::y
    class(*),allocatable::flat(:),out(:)
    logical::shifted
    allocate(flat,source=[x])
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y,source=out(1))
    type is(real(real32));allocate(y,source=out(1))
    type is(integer);allocate(y,source=out(1))
    type is(integer(int64));allocate(y,source=out(1))
    type is(logical);allocate(y,source=out(1))
    type is(integer(int8));allocate(y,source=out(1))
    type is(integer(int16));allocate(y,source=out(1))
    type is(complex(dp));allocate(y,source=out(1))
    type is(complex(real32));allocate(y,source=out(1))
    end select
  end subroutine
  subroutine scalar_i8(x,y,min_value)
    integer(int8),intent(in)::x
    class(*),intent(in),optional::min_value
    class(*),allocatable,intent(out)::y
    class(*),allocatable::flat(:),out(:)
    logical::shifted
    allocate(flat,source=[x])
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y,source=out(1))
    type is(real(real32));allocate(y,source=out(1))
    type is(integer);allocate(y,source=out(1))
    type is(integer(int64));allocate(y,source=out(1))
    type is(logical);allocate(y,source=out(1))
    type is(integer(int8));allocate(y,source=out(1))
    type is(integer(int16));allocate(y,source=out(1))
    type is(complex(dp));allocate(y,source=out(1))
    type is(complex(real32));allocate(y,source=out(1))
    end select
  end subroutine
  subroutine scalar_i16(x,y,min_value)
    integer(int16),intent(in)::x
    class(*),intent(in),optional::min_value
    class(*),allocatable,intent(out)::y
    class(*),allocatable::flat(:),out(:)
    logical::shifted
    allocate(flat,source=[x])
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y,source=out(1))
    type is(real(real32));allocate(y,source=out(1))
    type is(integer);allocate(y,source=out(1))
    type is(integer(int64));allocate(y,source=out(1))
    type is(logical);allocate(y,source=out(1))
    type is(integer(int8));allocate(y,source=out(1))
    type is(integer(int16));allocate(y,source=out(1))
    type is(complex(dp));allocate(y,source=out(1))
    type is(complex(real32));allocate(y,source=out(1))
    end select
  end subroutine
  subroutine scalar_c128(x,y,min_value)
    complex(dp),intent(in)::x
    class(*),intent(in),optional::min_value
    class(*),allocatable,intent(out)::y
    class(*),allocatable::flat(:),out(:)
    logical::shifted
    allocate(flat,source=[x])
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y,source=out(1))
    type is(real(real32));allocate(y,source=out(1))
    type is(integer);allocate(y,source=out(1))
    type is(integer(int64));allocate(y,source=out(1))
    type is(logical);allocate(y,source=out(1))
    type is(integer(int8));allocate(y,source=out(1))
    type is(integer(int16));allocate(y,source=out(1))
    type is(complex(dp));allocate(y,source=out(1))
    type is(complex(real32));allocate(y,source=out(1))
    end select
  end subroutine
  subroutine scalar_c64(x,y,min_value)
    complex(real32),intent(in)::x
    class(*),intent(in),optional::min_value
    class(*),allocatable,intent(out)::y
    class(*),allocatable::flat(:),out(:)
    logical::shifted
    allocate(flat,source=[x])
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y,source=out(1))
    type is(real(real32));allocate(y,source=out(1))
    type is(integer);allocate(y,source=out(1))
    type is(integer(int64));allocate(y,source=out(1))
    type is(logical);allocate(y,source=out(1))
    type is(integer(int8));allocate(y,source=out(1))
    type is(integer(int16));allocate(y,source=out(1))
    type is(complex(dp));allocate(y,source=out(1))
    type is(complex(real32));allocate(y,source=out(1))
    end select
  end subroutine
  subroutine vector(x,y,min_value)
    class(*),intent(in)::x(:)
    class(*),intent(in),optional::min_value
    class(*),allocatable,intent(out)::y(:)
    class(*),allocatable::flat(:),out(:)
    logical::shifted
    call require(size(x,kind=int64)>0,'make_nonnegative cannot reduce an empty array')
    call require(size(x,kind=int64)<huge(0),'make_nonnegative exceeds native index range')
    select type(x)
    type is(real(dp));allocate(flat,source=reshape(x,[size(x)]))
    type is(real(real32));allocate(flat,source=reshape(x,[size(x)]))
    type is(integer);allocate(flat,source=reshape(x,[size(x)]))
    type is(integer(int64));allocate(flat,source=reshape(x,[size(x)]))
    type is(logical);allocate(flat,source=reshape(x,[size(x)]))
    type is(integer(int8));allocate(flat,source=reshape(x,[size(x)]))
    type is(integer(int16));allocate(flat,source=reshape(x,[size(x)]))
    type is(complex(dp));allocate(flat,source=reshape(x,[size(x)]))
    type is(complex(real32));allocate(flat,source=reshape(x,[size(x)]))
    class default;call require(.false.,'unsupported make_nonnegative dtype')
    end select
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y(size(x)),source=out)
    type is(real(real32));allocate(y(size(x)),source=out)
    type is(integer);allocate(y(size(x)),source=out)
    type is(integer(int64));allocate(y(size(x)),source=out)
    type is(logical);allocate(y(size(x)),source=out)
    type is(integer(int8));allocate(y(size(x)),source=out)
    type is(integer(int16));allocate(y(size(x)),source=out)
    type is(complex(dp));allocate(y(size(x)),source=out)
    type is(complex(real32));allocate(y(size(x)),source=out)
    end select
  end subroutine
  subroutine matrix(x,y,min_value)
    class(*),intent(in)::x(:,:)
    class(*),intent(in),optional::min_value
    class(*),allocatable::y(:,:),flat(:),out(:)
    logical::shifted
    call require(size(x,kind=int64)>0,'make_nonnegative cannot reduce an empty array')
    call require(size(x,kind=int64)<huge(0),'make_nonnegative exceeds native index range')
    select type(x)
    type is(real(dp));allocate(flat,source=reshape(x,[size(x)]))
    type is(real(real32));allocate(flat,source=reshape(x,[size(x)]))
    type is(integer);allocate(flat,source=reshape(x,[size(x)]))
    type is(integer(int64));allocate(flat,source=reshape(x,[size(x)]))
    type is(logical);allocate(flat,source=reshape(x,[size(x)]))
    type is(integer(int8));allocate(flat,source=reshape(x,[size(x)]))
    type is(integer(int16));allocate(flat,source=reshape(x,[size(x)]))
    type is(complex(dp));allocate(flat,source=reshape(x,[size(x)]))
    type is(complex(real32));allocate(flat,source=reshape(x,[size(x)]))
    class default;call require(.false.,'unsupported make_nonnegative dtype')
    end select
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y(size(x,1),size(x,2)),source=reshape(out,shape(x)))
    type is(real(real32));allocate(y(size(x,1),size(x,2)),source=reshape(out,shape(x)))
    type is(integer);allocate(y(size(x,1),size(x,2)),source=reshape(out,shape(x)))
    type is(integer(int64));allocate(y(size(x,1),size(x,2)),source=reshape(out,shape(x)))
    type is(logical);allocate(y(size(x,1),size(x,2)),source=reshape(out,shape(x)))
    type is(integer(int8));allocate(y(size(x,1),size(x,2)),source=reshape(out,shape(x)))
    type is(integer(int16));allocate(y(size(x,1),size(x,2)),source=reshape(out,shape(x)))
    type is(complex(dp));allocate(y(size(x,1),size(x,2)),source=reshape(out,shape(x)))
    type is(complex(real32));allocate(y(size(x,1),size(x,2)),source=reshape(out,shape(x)))
    end select
  end subroutine
  subroutine tensor(x,y,min_value)
    class(*),intent(in)::x(:,:,:)
    class(*),intent(in),optional::min_value
    class(*),allocatable::y(:,:,:),flat(:),out(:)
    logical::shifted
    call require(size(x,kind=int64)>0,'make_nonnegative cannot reduce an empty array')
    call require(size(x,kind=int64)<huge(0),'make_nonnegative exceeds native index range')
    select type(x)
    type is(real(dp));allocate(flat,source=reshape(x,[size(x)]))
    type is(real(real32));allocate(flat,source=reshape(x,[size(x)]))
    type is(integer);allocate(flat,source=reshape(x,[size(x)]))
    type is(integer(int64));allocate(flat,source=reshape(x,[size(x)]))
    type is(logical);allocate(flat,source=reshape(x,[size(x)]))
    type is(integer(int8));allocate(flat,source=reshape(x,[size(x)]))
    type is(integer(int16));allocate(flat,source=reshape(x,[size(x)]))
    type is(complex(dp));allocate(flat,source=reshape(x,[size(x)]))
    type is(complex(real32));allocate(flat,source=reshape(x,[size(x)]))
    class default;call require(.false.,'unsupported make_nonnegative dtype')
    end select
    out=core(flat,min_value,shifted,.false.)
    select type(out)
    type is(real(dp));allocate(y(size(x,1),size(x,2),size(x,3)),source=reshape(out,shape(x)))
    type is(real(real32));allocate(y(size(x,1),size(x,2),size(x,3)),source=reshape(out,shape(x)))
    type is(integer);allocate(y(size(x,1),size(x,2),size(x,3)),source=reshape(out,shape(x)))
    type is(integer(int64));allocate(y(size(x,1),size(x,2),size(x,3)),source=reshape(out,shape(x)))
    type is(logical);allocate(y(size(x,1),size(x,2),size(x,3)),source=reshape(out,shape(x)))
    type is(integer(int8));allocate(y(size(x,1),size(x,2),size(x,3)),source=reshape(out,shape(x)))
    type is(integer(int16));allocate(y(size(x,1),size(x,2),size(x,3)),source=reshape(out,shape(x)))
    type is(complex(dp));allocate(y(size(x,1),size(x,2),size(x,3)),source=reshape(out,shape(x)))
    type is(complex(real32));allocate(y(size(x,1),size(x,2),size(x,3)),source=reshape(out,shape(x)))
    end select
  end subroutine
  subroutine sparse(x,y,min_value)
    type(csr_matrix),intent(inout)::x
    class(*),intent(in),optional::min_value
    type(csr_matrix),intent(out)::y
    type(csr_matrix)::z
    class(*),allocatable::probe(:)
    type(ieee_status_type)::status
    real(dp)::minimum
    integer::i,k,dest,start,first,last
    logical::shifted
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'make_nonnegative cannot reduce an empty CSR matrix')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    if(x%nnz()>0)then
      z=svm_sorted(x);dest=1
      do i=1,x%n_rows
        first=z%indptr(i);last=z%indptr(i+1)-1
        z%indptr(i)=dest;start=dest
        do k=first,last
          if(dest>start)then
            if(z%indices(dest-1)==z%indices(k))then
              z%data(dest-1)=z%data(dest-1)+z%data(k);cycle
            end if
          end if
          z%indices(dest)=z%indices(k);z%data(dest)=z%data(k);dest=dest+1
        end do
      end do
      z%indptr(x%n_rows+1)=dest
      z%indices=z%indices(:dest-1);z%data=z%data(:dest-1);x=z
      minimum=minval(x%data)
      do k=1,x%nnz()
        if(ieee_is_nan(x%data(k)))then
          minimum=x%data(k);exit
        end if
      end do
      if(int(x%nnz(),int64)/=int(x%n_rows,int64)*x%n_cols)then
        if(.not.ieee_is_nan(minimum))minimum=min(0._dp,minimum)
      end if
    else
      minimum=0
    end if
    probe=core([minimum],min_value,shifted,.true.)
    call require(.not.shifted,'cannot make a sparse matrix nonnegative by adding a value to every entry')
    y=x
    call ieee_set_status(status)
  end subroutine
end module
