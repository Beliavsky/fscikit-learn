program csc_density
  use sklearn,only:dp,csc_matrix,csc_from_arrays,density
  implicit none
  type(csc_matrix)::x
  real(dp)::value
  x=csc_from_arrays(2,2,[1,4,4],[1,1,2,1],[0._dp,1._dp,-1._dp,99._dp])
  value=density(x)
  if(value/=.75_dp)error stop 'CSC stored density'
  print *,'CSC density:',value
  x=csc_from_arrays(1,1,[1,4],[1,1,1],[0._dp,1._dp,-1._dp])
  value=density(x)
  if(value/=3._dp)error stop 'CSC duplicate density'
  print *,'CSC duplicate density:',value
end program
