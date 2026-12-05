program csc_median_example
  use sklearn,only:dp,csc_matrix,csc_from_dense,csc_from_arrays,csc_median_axis_0
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(csc_matrix)::x
  real(dp)::a(5,3)
  real(dp),allocatable::median(:)
  a(:,1)=[-5,0,2,0,9];a(:,2)=2;a(:,3)=[1,3,5,7,9]
  x=csc_from_dense(a);median=csc_median_axis_0(x)
  if(any(median/=[0._dp,2._dp,5._dp]))error stop 'incorrect CSC facade medians'
  print *,'CSC column medians:',median
  x=csc_from_arrays(5,1,[1,2],[1],[ieee_value(0._dp,ieee_quiet_nan)])
  median=csc_median_axis_0(x)
  if(median(1)/=0)error stop 'incorrect Source implicit-zero median'
  print *,'CSC implicit-zero median:',median
end program
