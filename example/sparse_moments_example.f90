program sparse_moments_example
  use sklearn,only:mean_variance_axis,incr_mean_variance_axis,csr_matrix,csr_from_arrays,dp
  implicit none
  type(csr_matrix)::x
  real(dp),allocatable::m(:),v(:),n(:),old_mean(:),old_var(:),old_n(:)
  x=csr_from_arrays(2,3,[1,3,4],[1,3,2],[2._dp,4._dp,6._dp])
  call mean_variance_axis(x,0,m,v,sum_weights=n)
  print *,'Column means:',m
  old_mean=m;old_var=v;old_n=n
  call incr_mean_variance_axis(x,0,old_mean,old_var,old_n,m,v,n)
  print *,'Combined means:',m
end program
