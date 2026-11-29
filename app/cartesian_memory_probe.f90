program cartesian_memory_probe
  use sklearn_cartesian,only:cartesian,cartesian_axis,cartesian_into
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64,real32
  implicit none
  integer,parameter::n=1000000
  type(cartesian_axis)::axes(3)
  class(*),allocatable::grid(:,:)
  real(dp),allocatable::buffer(:,:)
  integer::i
  axes(1)%values=[(int(i,int64),i=1,100)]
  axes(2)%values=[(real(i,real32),i=101,200)]
  axes(3)%values=[(real(i,dp),i=201,300)]
  grid=cartesian(axes)
  select type(grid)
  type is(real(dp))
    call require(all(shape(grid)==[n,3]),'large cartesian shape and type')
    do i=1,n
      call require(grid(i,1)==(i-1)/10000+1,'large first axis')
      call require(grid(i,2)==mod((i-1)/100,100)+101,'large second axis')
      call require(grid(i,3)==mod(i-1,100)+201,'large third axis')
    end do
  class default;error stop 'large cartesian promotion failed'
  end select
  deallocate(grid);allocate(buffer(n,4));buffer=-999;call cartesian_into(axes,buffer)
  do i=1,n
    call require(all(buffer(i,:3)==[real((i-1)/10000+1,dp),real(mod((i-1)/100,100)+101,dp), &
      real(mod(i-1,100)+201,dp)]),'large supplied buffer')
  end do
  call require(all(buffer(:,4)==-999),'large extra output column preserved')
  print *,'large cartesian: PASS',n,3
end program
