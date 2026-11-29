program sparse_operations_example
  use sklearn,only:min_max_axis,inplace_row_scale,csr_matrix,csr_from_arrays,dp
  implicit none
  type(csr_matrix)::x
  real(dp),allocatable::lo(:),hi(:)
  x=csr_from_arrays(2,3,[1,3,4],[1,3,2],[-2._dp,4._dp,6._dp])
  call inplace_row_scale(x,[2._dp,.5_dp]);call min_max_axis(x,1,lo,hi)
  print *,'Row minima:',lo
  print *,'Row maxima:',hi
end program
