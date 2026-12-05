program csc_moments
  use sklearn,only:dp,csc_matrix,csc_from_arrays,mean_variance_axis,incr_mean_variance_axis
  implicit none
  type(csc_matrix)::x
  real(dp),allocatable::m(:),v(:),n(:),lm(:),lv(:)
  real(dp)::counts(3)
  x=csc_from_arrays(4,3,[1,2,3,5],[1,1,1,2],[8._dp,1._dp,2._dp,5._dp])
  call mean_variance_axis(x,0,m,v,sum_weights=n)
  if(any(m/=[2._dp,.25_dp,1.75_dp]).or.any(v/=[12._dp,.1875_dp,4.1875_dp]))error stop 'CSC moments'
  print *,'CSC means:',m
  lm=m;lv=v;counts=n
  call incr_mean_variance_axis(x,0,lm,lv,counts,m,v,n,weights=1._dp)
  if(any(m/=[2._dp,.25_dp,1.75_dp]).or.any(n/=8))error stop 'CSC incremental moments'
  print *,'CSC updated counts:',n
end program
