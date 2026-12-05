program csc_norms
  use sklearn,only:dp,csc_matrix,csc_from_arrays,row_norms
  implicit none
  type(csc_matrix)::x
  real(dp),allocatable::values(:)
  x=csc_from_arrays(3,2,[1,3,4],[1,1,2],[3._dp,-4._dp,12._dp])
  values=row_norms(x)
  if(any(values/=[5._dp,12._dp,0._dp]))error stop 'CSC norms'
  print *,'CSC norms:',values
  values=row_norms(x,squared=.true.)
  if(any(values/=[25._dp,144._dp,0._dp]))error stop 'CSC squared norms'
  print *,'CSC squared norms:',values
end program
