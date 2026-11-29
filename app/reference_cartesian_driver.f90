program reference_cartesian_driver
  use sklearn_cartesian,only:cartesian,cartesian_axis,cartesian_into
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  implicit none
  type(cartesian_axis),allocatable::axes(:)
  class(*),allocatable::grid(:,:)
  integer::cases,index,mode,n,kind,rows,cols,j,length
  character(32)::arg
  call get_command_argument(1,arg)
  select case(trim(arg))
  case('empty_list');allocate(axes(0));grid=cartesian(axes)
  case('many_axes')
    allocate(axes(64));do j=1,64;axes(j)%values=[1];end do;grid=cartesian(axes)
  case('unallocated');allocate(axes(1));grid=cartesian(axes)
  case('unsupported');allocate(axes(1));axes(1)%values=['x'];grid=cartesian(axes)
  case('index_range')
    allocate(axes(2));allocate(integer::axes(1)%values(50000),axes(2)%values(50000));grid=cartesian(axes)
  case('rows')
    allocate(axes(1));axes(1)%values=[1,2];allocate(real(dp)::grid(1,1));call cartesian_into(axes,grid)
  case('columns')
    allocate(axes(2));axes(1)%values=[1,2];axes(2)%values=[3,4]
    allocate(real(dp)::grid(4,1));call cartesian_into(axes,grid)
  end select
  if(len_trim(arg)>0)error stop 'invalid cartesian input accepted'
  read(*,*)cases
  do index=1,cases
    read(*,*)mode,n,kind,rows,cols;allocate(axes(n))
    do j=1,n
      read(*,*)kind,length;call allocate_axis(axes(j),kind,length)
      if(length>0)then
        select type(values=>axes(j)%values)
        type is(real(dp));read(*,*)values
        type is(real(real32));read(*,*)values
        type is(integer);read(*,*)values
        type is(integer(int64));read(*,*)values
        type is(logical);read(*,*)values
        type is(integer(int8));read(*,*)values
        type is(integer(int16));read(*,*)values
        type is(complex(dp));read(*,*)values
        type is(complex(real32));read(*,*)values
        end select
      end if
    end do
    if(mode==0)then
      grid=cartesian(axes)
    else
      read(*,*)kind
      call allocate_grid(grid,kind,rows,cols);call cartesian_into(axes,grid)
    end if
    print *,'case',index;call emit_grid(grid)
    do j=1,n
      print *,'axis',j,size(axes(j)%values);call emit_values(axes(j)%values)
    end do
    deallocate(grid,axes)
  end do
contains
  subroutine allocate_axis(axis,kind,n)
    type(cartesian_axis),intent(out)::axis
    integer,intent(in)::kind,n
    select case(kind)
    case(0);allocate(real(dp)::axis%values(n))
    case(1);allocate(real(real32)::axis%values(n))
    case(2);allocate(integer::axis%values(n))
    case(3);allocate(integer(int64)::axis%values(n))
    case(4);allocate(logical::axis%values(n))
    case(5);allocate(integer(int8)::axis%values(n))
    case(6);allocate(integer(int16)::axis%values(n))
    case(7);allocate(complex(dp)::axis%values(n))
    case(8);allocate(complex(real32)::axis%values(n))
    end select
  end subroutine
  subroutine allocate_grid(out,kind,n,m)
    class(*),allocatable,intent(out)::out(:,:)
    integer,intent(in)::kind,n,m
    select case(kind)
    case(0);allocate(real(dp)::out(n,m))
    case(1);allocate(real(real32)::out(n,m))
    case(2);allocate(integer::out(n,m))
    case(3);allocate(integer(int64)::out(n,m))
    case(4);allocate(logical::out(n,m))
    case(5);allocate(integer(int8)::out(n,m))
    case(6);allocate(integer(int16)::out(n,m))
    case(7);allocate(complex(dp)::out(n,m))
    case(8);allocate(complex(real32)::out(n,m))
    end select
    select type(out)
    type is(real(dp));out=88
    type is(real(real32));out=88
    type is(integer);out=88
    type is(integer(int64));out=88
    type is(logical);out=.true.
    type is(integer(int8));out=88
    type is(integer(int16));out=88
    type is(complex(dp));out=88
    type is(complex(real32));out=88
    end select
  end subroutine
  subroutine emit_grid(out)
    class(*),intent(in)::out(:,:)
    integer::kind
    select type(out)
    type is(real(dp));kind=0
    type is(real(real32));kind=1
    type is(integer);kind=2
    type is(integer(int64));kind=3
    type is(logical);kind=4
    type is(integer(int8));kind=5
    type is(integer(int16));kind=6
    type is(complex(dp));kind=7
    type is(complex(real32));kind=8
    end select
    print *,'result',kind,size(out,1),size(out,2)
    select type(out)
    type is(real(dp));call emit_values(reshape(out,[size(out)]))
    type is(real(real32));call emit_values(reshape(out,[size(out)]))
    type is(integer);call emit_values(reshape(out,[size(out)]))
    type is(integer(int64));call emit_values(reshape(out,[size(out)]))
    type is(logical);call emit_values(reshape(out,[size(out)]))
    type is(integer(int8));call emit_values(reshape(out,[size(out)]))
    type is(integer(int16));call emit_values(reshape(out,[size(out)]))
    type is(complex(dp));call emit_values(reshape(out,[size(out)]))
    type is(complex(real32));call emit_values(reshape(out,[size(out)]))
    end select
  end subroutine
  subroutine emit_values(values)
    class(*),intent(in)::values(:)
    if(size(values)==0)return
    select type(values)
    type is(real(dp));print '(*(es25.16e3,1x))',values
    type is(real(real32));print '(*(es25.16e3,1x))',real(values,dp)
    type is(integer);print *,values
    type is(integer(int64));print *,values
    type is(logical);print *,merge(1,0,values)
    type is(integer(int8));print *,values
    type is(integer(int16));print *,values
    type is(complex(dp));print '(*(es25.16e3,1x))',real(values,dp);print '(*(es25.16e3,1x))',aimag(values)
    type is(complex(real32))
      print '(*(es25.16e3,1x))',real(values,dp);print '(*(es25.16e3,1x))',real(aimag(values),dp)
    end select
  end subroutine
end program
