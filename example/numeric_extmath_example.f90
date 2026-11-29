program numeric_extmath_example
  use sklearn,only:dp,row_norms,squared_norm,softmax,softmax_inplace
  implicit none
  real(dp)::x(2,3)
  real(dp),allocatable::probabilities(:,:)
  x(1,:)=[3._dp,4._dp,0._dp];x(2,:)=[1000._dp,1001._dp,1002._dp]
  print *,'Row lengths:',row_norms(x)
  print *,'Frobenius square:',squared_norm(x)
  probabilities=softmax(x)
  print *,'First row probabilities:',probabilities(1,:)
  call softmax_inplace(x)
  print *,'In-place row sums:',sum(x,dim=2)
end program
