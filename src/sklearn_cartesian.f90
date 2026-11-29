! sklearn 1.6.1 utils/extmath.py cartesian (BSD-3-Clause).
! Native ragged numeric axes, promotion, streaming index and buffer adapters
! are MIT contributions; see THIRD_PARTY_NOTICES.md and retained sklearn terms.
module sklearn_cartesian
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::cartesian_axis,cartesian,cartesian_into
  type::cartesian_axis
    class(*),allocatable::values(:)
  end type
contains
  integer function dtype(values)result(tag)
    class(*),intent(in)::values(:)
    select type(values)
    type is(real(dp));tag=0
    type is(real(real32));tag=1
    type is(integer);tag=2
    type is(integer(int64));tag=3
    type is(logical);tag=4
    type is(integer(int8));tag=5
    type is(integer(int16));tag=6
    type is(complex(dp));tag=7
    type is(complex(real32));tag=8
    class default;tag=-1;call require(.false.,'unsupported cartesian dtype')
    end select
  end function
  subroutine dimensions(axes,rows,kind)
    type(cartesian_axis),intent(in)::axes(:)
    integer,intent(out)::rows,kind
    integer::j,tag,integer_bits,real_bits
    integer(int64)::product
    logical::is_complex,empty
    call require(size(axes)>0.and.size(axes)<=63,'cartesian requires one to 63 axes')
    integer_bits=0;real_bits=0;is_complex=.false.;empty=.false.
    do j=1,size(axes)
      call require(allocated(axes(j)%values),'cartesian axis is unallocated')
      call require(size(axes(j)%values,kind=int64)<huge(0),'cartesian axis exceeds native index range')
      empty=empty.or.size(axes(j)%values)==0;tag=dtype(axes(j)%values)
      select case(tag)
      case(0);real_bits=64
      case(1);real_bits=max(real_bits,32)
      case(2);integer_bits=max(integer_bits,32)
      case(3);integer_bits=64
      case(5);integer_bits=max(integer_bits,8)
      case(6);integer_bits=max(integer_bits,16)
      case(7);is_complex=.true.;real_bits=64
      case(8);is_complex=.true.;real_bits=max(real_bits,32)
      end select
    end do
    if(real_bits>0)then
      if(integer_bits>=32)real_bits=64
      if(is_complex)then
        kind=8;if(real_bits==64)kind=7
      else
        kind=1;if(real_bits==64)kind=0
      end if
    else
      select case(integer_bits)
      case(0);kind=4
      case(8);kind=5
      case(16);kind=6
      case(32);kind=2
      case(64);kind=3
      end select
    end if
    product=0
    if(.not.empty)then
      product=1
      do j=1,size(axes)
        call require(product<=(huge(0)-1)/int(size(axes(j)%values),int64),'cartesian result exceeds native index range')
        product=product*size(axes(j)%values)
      end do
    end if
    rows=int(product)
  end subroutine
  function cartesian(axes)result(out)
    type(cartesian_axis),intent(in)::axes(:)
    class(*),allocatable::out(:,:)
    integer::rows,kind
    call dimensions(axes,rows,kind)
    select case(kind)
    case(0);allocate(real(dp)::out(rows,size(axes)))
    case(1);allocate(real(real32)::out(rows,size(axes)))
    case(2);allocate(integer::out(rows,size(axes)))
    case(3);allocate(integer(int64)::out(rows,size(axes)))
    case(4);allocate(logical::out(rows,size(axes)))
    case(5);allocate(integer(int8)::out(rows,size(axes)))
    case(6);allocate(integer(int16)::out(rows,size(axes)))
    case(7);allocate(complex(dp)::out(rows,size(axes)))
    case(8);allocate(complex(real32)::out(rows,size(axes)))
    end select
    call cartesian_into(axes,out)
  end function
  subroutine cartesian_into(axes,out)
    type(cartesian_axis),intent(in)::axes(:)
    class(*),intent(inout)::out(:,:)
    type(ieee_status_type)::status
    integer::rows,kind
    call dimensions(axes,rows,kind)
    call require(size(out,1,kind=int64)<huge(0).and.size(out,2,kind=int64)<huge(0), &
      'cartesian output exceeds native index range')
    call require(rows==size(out,1).or.rows==1,'cartesian rows cannot broadcast into output')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    select type(out)
    type is(real(dp));call fill_r64(axes,out,rows)
    type is(real(real32));call fill_r32(axes,out,rows)
    type is(integer);call fill_i32(axes,out,rows)
    type is(integer(int64));call fill_i64(axes,out,rows)
    type is(logical);call fill_bool(axes,out,rows)
    type is(integer(int8));call fill_i8(axes,out,rows)
    type is(integer(int16));call fill_i16(axes,out,rows)
    type is(complex(dp));call fill_c128(axes,out,rows)
    type is(complex(real32));call fill_c64(axes,out,rows)
    class default;call require(.false.,'unsupported cartesian output dtype')
    end select
    call ieee_set_status(status)
  end subroutine
  subroutine fill_r64(axes,out,rows)
    type(cartesian_axis),intent(in)::axes(:)
    real(dp),intent(inout)::out(:,:)
    integer,intent(in)::rows
    integer::j,i,index,stride,length
    stride=max(1,rows)
    do j=1,size(axes)
      call require(j<=size(out,2),'cartesian output has too few columns')
      length=size(axes(j)%values)
      if(rows>0)stride=stride/length
      do i=1,size(out,1)
        index=mod((i-1)/stride,length)+1
        select type(values=>axes(j)%values)
        type is(real(dp));out(i,j)=values(index)
        type is(real(real32));out(i,j)=values(index)
        type is(integer);out(i,j)=values(index)
        type is(integer(int64));out(i,j)=values(index)
        type is(logical);out(i,j)=merge(1,0,values(index))
        type is(integer(int8));out(i,j)=values(index)
        type is(integer(int16));out(i,j)=values(index)
        type is(complex(dp));out(i,j)=values(index)
        type is(complex(real32));out(i,j)=values(index)
        end select
      end do
    end do
  end subroutine
  subroutine fill_r32(axes,out,rows)
    type(cartesian_axis),intent(in)::axes(:)
    real(real32),intent(inout)::out(:,:)
    integer,intent(in)::rows
    integer::j,i,index,stride,length
    stride=max(1,rows)
    do j=1,size(axes)
      call require(j<=size(out,2),'cartesian output has too few columns')
      length=size(axes(j)%values)
      if(rows>0)stride=stride/length
      do i=1,size(out,1)
        index=mod((i-1)/stride,length)+1
        select type(values=>axes(j)%values)
        type is(real(dp));out(i,j)=values(index)
        type is(real(real32));out(i,j)=values(index)
        type is(integer);out(i,j)=values(index)
        type is(integer(int64));out(i,j)=values(index)
        type is(logical);out(i,j)=merge(1,0,values(index))
        type is(integer(int8));out(i,j)=values(index)
        type is(integer(int16));out(i,j)=values(index)
        type is(complex(dp));out(i,j)=values(index)
        type is(complex(real32));out(i,j)=values(index)
        end select
      end do
    end do
  end subroutine
  subroutine fill_i32(axes,out,rows)
    type(cartesian_axis),intent(in)::axes(:)
    integer,intent(inout)::out(:,:)
    integer,intent(in)::rows
    integer::j,i,index,stride,length
    stride=max(1,rows)
    do j=1,size(axes)
      call require(j<=size(out,2),'cartesian output has too few columns')
      length=size(axes(j)%values)
      if(rows>0)stride=stride/length
      do i=1,size(out,1)
        index=mod((i-1)/stride,length)+1
        select type(values=>axes(j)%values)
        type is(real(dp));out(i,j)=values(index)
        type is(real(real32));out(i,j)=values(index)
        type is(integer);out(i,j)=values(index)
        type is(integer(int64));out(i,j)=values(index)
        type is(logical);out(i,j)=merge(1,0,values(index))
        type is(integer(int8));out(i,j)=values(index)
        type is(integer(int16));out(i,j)=values(index)
        type is(complex(dp));out(i,j)=values(index)
        type is(complex(real32));out(i,j)=values(index)
        end select
      end do
    end do
  end subroutine
  subroutine fill_i64(axes,out,rows)
    type(cartesian_axis),intent(in)::axes(:)
    integer(int64),intent(inout)::out(:,:)
    integer,intent(in)::rows
    integer::j,i,index,stride,length
    stride=max(1,rows)
    do j=1,size(axes)
      call require(j<=size(out,2),'cartesian output has too few columns')
      length=size(axes(j)%values)
      if(rows>0)stride=stride/length
      do i=1,size(out,1)
        index=mod((i-1)/stride,length)+1
        select type(values=>axes(j)%values)
        type is(real(dp));out(i,j)=values(index)
        type is(real(real32));out(i,j)=values(index)
        type is(integer);out(i,j)=values(index)
        type is(integer(int64));out(i,j)=values(index)
        type is(logical);out(i,j)=merge(1,0,values(index))
        type is(integer(int8));out(i,j)=values(index)
        type is(integer(int16));out(i,j)=values(index)
        type is(complex(dp));out(i,j)=values(index)
        type is(complex(real32));out(i,j)=values(index)
        end select
      end do
    end do
  end subroutine
  subroutine fill_bool(axes,out,rows)
    type(cartesian_axis),intent(in)::axes(:)
    logical,intent(inout)::out(:,:)
    integer,intent(in)::rows
    integer::j,i,index,stride,length
    stride=max(1,rows)
    do j=1,size(axes)
      call require(j<=size(out,2),'cartesian output has too few columns')
      length=size(axes(j)%values)
      if(rows>0)stride=stride/length
      do i=1,size(out,1)
        index=mod((i-1)/stride,length)+1
        select type(values=>axes(j)%values)
        type is(real(dp));out(i,j)=values(index)/=0
        type is(real(real32));out(i,j)=values(index)/=0
        type is(integer);out(i,j)=values(index)/=0
        type is(integer(int64));out(i,j)=values(index)/=0
        type is(logical);out(i,j)=values(index)
        type is(integer(int8));out(i,j)=values(index)/=0
        type is(integer(int16));out(i,j)=values(index)/=0
        type is(complex(dp));out(i,j)=values(index)/=(0.,0.)
        type is(complex(real32));out(i,j)=values(index)/=(0.,0.)
        end select
      end do
    end do
  end subroutine
  subroutine fill_i8(axes,out,rows)
    type(cartesian_axis),intent(in)::axes(:)
    integer(int8),intent(inout)::out(:,:)
    integer,intent(in)::rows
    integer::j,i,index,stride,length
    stride=max(1,rows)
    do j=1,size(axes)
      call require(j<=size(out,2),'cartesian output has too few columns')
      length=size(axes(j)%values)
      if(rows>0)stride=stride/length
      do i=1,size(out,1)
        index=mod((i-1)/stride,length)+1
        select type(values=>axes(j)%values)
        type is(real(dp));out(i,j)=values(index)
        type is(real(real32));out(i,j)=values(index)
        type is(integer);out(i,j)=values(index)
        type is(integer(int64));out(i,j)=values(index)
        type is(logical);out(i,j)=merge(1,0,values(index))
        type is(integer(int8));out(i,j)=values(index)
        type is(integer(int16));out(i,j)=values(index)
        type is(complex(dp));out(i,j)=values(index)
        type is(complex(real32));out(i,j)=values(index)
        end select
      end do
    end do
  end subroutine
  subroutine fill_i16(axes,out,rows)
    type(cartesian_axis),intent(in)::axes(:)
    integer(int16),intent(inout)::out(:,:)
    integer,intent(in)::rows
    integer::j,i,index,stride,length
    stride=max(1,rows)
    do j=1,size(axes)
      call require(j<=size(out,2),'cartesian output has too few columns')
      length=size(axes(j)%values)
      if(rows>0)stride=stride/length
      do i=1,size(out,1)
        index=mod((i-1)/stride,length)+1
        select type(values=>axes(j)%values)
        type is(real(dp));out(i,j)=values(index)
        type is(real(real32));out(i,j)=values(index)
        type is(integer);out(i,j)=values(index)
        type is(integer(int64));out(i,j)=values(index)
        type is(logical);out(i,j)=merge(1,0,values(index))
        type is(integer(int8));out(i,j)=values(index)
        type is(integer(int16));out(i,j)=values(index)
        type is(complex(dp));out(i,j)=values(index)
        type is(complex(real32));out(i,j)=values(index)
        end select
      end do
    end do
  end subroutine
  subroutine fill_c128(axes,out,rows)
    type(cartesian_axis),intent(in)::axes(:)
    complex(dp),intent(inout)::out(:,:)
    integer,intent(in)::rows
    integer::j,i,index,stride,length
    stride=max(1,rows)
    do j=1,size(axes)
      call require(j<=size(out,2),'cartesian output has too few columns')
      length=size(axes(j)%values)
      if(rows>0)stride=stride/length
      do i=1,size(out,1)
        index=mod((i-1)/stride,length)+1
        select type(values=>axes(j)%values)
        type is(real(dp));out(i,j)=values(index)
        type is(real(real32));out(i,j)=values(index)
        type is(integer);out(i,j)=values(index)
        type is(integer(int64));out(i,j)=values(index)
        type is(logical);out(i,j)=cmplx(merge(1._dp,0._dp,values(index)),0._dp,kind=dp)
        type is(integer(int8));out(i,j)=values(index)
        type is(integer(int16));out(i,j)=values(index)
        type is(complex(dp));out(i,j)=values(index)
        type is(complex(real32));out(i,j)=values(index)
        end select
      end do
    end do
  end subroutine
  subroutine fill_c64(axes,out,rows)
    type(cartesian_axis),intent(in)::axes(:)
    complex(real32),intent(inout)::out(:,:)
    integer,intent(in)::rows
    integer::j,i,index,stride,length
    stride=max(1,rows)
    do j=1,size(axes)
      call require(j<=size(out,2),'cartesian output has too few columns')
      length=size(axes(j)%values)
      if(rows>0)stride=stride/length
      do i=1,size(out,1)
        index=mod((i-1)/stride,length)+1
        select type(values=>axes(j)%values)
        type is(real(dp));out(i,j)=values(index)
        type is(real(real32));out(i,j)=values(index)
        type is(integer);out(i,j)=values(index)
        type is(integer(int64));out(i,j)=values(index)
        type is(logical);out(i,j)=cmplx(merge(1._real32,0._real32,values(index)),0._real32,kind=real32)
        type is(integer(int8));out(i,j)=values(index)
        type is(integer(int16));out(i,j)=values(index)
        type is(complex(dp));out(i,j)=values(index)
        type is(complex(real32));out(i,j)=values(index)
        end select
      end do
    end do
  end subroutine
end module
