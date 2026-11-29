program cartesian_example
  use sklearn,only:dp,cartesian_axis,cartesian,cartesian_into
  implicit none
  type(cartesian_axis)::axes(2)
  class(*),allocatable::grid(:,:)
  real(dp)::buffer(6,2)
  integer::i
  axes(1)%values=[1._dp,2._dp,3._dp];axes(2)%values=[4._dp,5._dp]
  grid=cartesian(axes)
  select type(grid)
  type is(real(dp))
    do i=1,size(grid,1);print *,grid(i,:);end do
  end select
  call cartesian_into(axes,buffer)
  print *,'Last combination in supplied buffer:',buffer(6,:)
end program
