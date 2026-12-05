program csc_extrema
  use sklearn,only:dp,csc_matrix,csc_from_arrays,min_max_axis
  implicit none
  type(csc_matrix)::x
  real(dp),allocatable::lo(:),hi(:)
  x=csc_from_arrays(3,2,[1,4,5],[2,1,2,3],[4._dp,-2._dp,-1._dp,5._dp])
  call min_max_axis(x,0,lo,hi)
  if(any(lo/=[-2._dp,0._dp]).or.any(hi/=[3._dp,5._dp]))error stop 'CSC extrema'
  print *,'Column minima:',lo
  print *,'Column maxima:',hi
end program
