program reference_stable_cumsum_driver
  use sklearn_cumulative,only:stable_cumsum
  use sklearn_common,only:dp
  use,intrinsic::iso_fortran_env,only:int64,real32
  implicit none
  class(*),allocatable::x(:,:)
  real(dp),allocatable::vector(:),matrix(:,:)
  real(dp)::rtol,atol
  integer::kind,rank,n,m,axis
  logical::bad
  character(32)::arg
  call get_command_argument(1,arg)
  select case(trim(arg))
  case('empty_vector');call stable_cumsum([real(dp)::],vector)
  case('empty_flat');call stable_cumsum(reshape([real(dp)::],[0,2]),vector)
  case('empty_axis0');call stable_cumsum(reshape([real(dp)::],[0,2]),matrix,axis=0)
  case('empty_axis1');call stable_cumsum(reshape([real(dp)::],[2,0]),matrix,axis=1)
  case('axis_vector');call stable_cumsum([1._dp],vector,axis=1)
  case('axis_scalar');call stable_cumsum(1._dp,vector,axis=-2)
  case('axis_matrix');call stable_cumsum(reshape([1._dp],[1,1]),matrix,axis=2)
  case('dtype');call stable_cumsum(['abc'],vector)
  end select
  if(len_trim(arg)>0)error stop 'invalid stable_cumsum input accepted'
  read(*,*)kind,rank,n,m,axis,rtol,atol
  select case(kind)
  case(0);allocate(real(dp)::x(n,m))
  case(1);allocate(real(real32)::x(n,m))
  case(2);allocate(integer::x(n,m))
  case(3);allocate(integer(int64)::x(n,m))
  case(4);allocate(logical::x(n,m))
  case default;error stop 'unknown dtype'
  end select
  if(size(x)>0)then
    select type(x)
    type is(real(dp));read(*,*)x
    type is(real(real32));read(*,*)x
    type is(integer);read(*,*)x
    type is(integer(int64));read(*,*)x
    type is(logical);read(*,*)x
    end select
  end if
  if(rank==0)then
    if(axis==99)then
      call stable_cumsum(x(1,1),vector,rtol=rtol,atol=atol,unstable=bad)
    else
      call stable_cumsum(x(1,1),vector,axis,rtol,atol,bad)
    end if
  else if(rank==1)then
    if(axis==99)then
      call stable_cumsum(x(:,1),vector,rtol=rtol,atol=atol,unstable=bad)
    else
      call stable_cumsum(x(:,1),vector,axis,rtol,atol,bad)
    end if
  else if(axis==99)then
    call stable_cumsum(x,vector,rtol=rtol,atol=atol,unstable=bad)
  else
    call stable_cumsum(x,matrix,axis,rtol,atol,bad)
  end if
  print *,'unstable',merge(1,0,bad)
  if(allocated(vector))then
    call emit('result',vector)
  else
    call emit('result',reshape(matrix,[size(matrix)]))
  end if
  print *,'input',size(x)
  select type(x)
  type is(real(dp));if(size(x)>0)print '(*(es25.16e3,1x))',x
  type is(real(real32));if(size(x)>0)print '(*(es25.16e3,1x))',real(x,dp)
  type is(integer);if(size(x)>0)print *,x
  type is(integer(int64));if(size(x)>0)print *,x
  type is(logical);if(size(x)>0)print *,merge(1,0,x)
  end select
contains
  subroutine emit(label,values)
    character(*),intent(in)::label
    real(dp),intent(in)::values(:)
    print *,label,size(values)
    if(size(values)>0)print '(*(es25.16e3,1x))',values
  end subroutine
end program
