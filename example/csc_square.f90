program csc_square
  use sklearn,only:dp,csc_matrix,csc_from_arrays,safe_sqr,safe_sqr_inplace
  implicit none
  type(csc_matrix)::x,y
  x=csc_from_arrays(2,2,[1,4,4],[1,1,2,1],[2._dp,-3._dp,-0._dp,7._dp])
  y=safe_sqr(x)
  if(size(y%data)/=3.or.any(y%data/=[4._dp,9._dp,0._dp]))error stop 'CSC copied square'
  print *,'CSC copied square:',y%data
  call safe_sqr_inplace(x)
  if(any(x%data/=[4._dp,9._dp,0._dp,49._dp]))error stop 'CSC in-place square'
  print *,'CSC in-place square:',x%data
end program
