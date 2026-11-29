program stable_cumsum_example
  use sklearn,only:dp,stable_cumsum
  implicit none
  real(dp),allocatable::prefix(:),columns(:,:)
  real(dp)::x(2,3)
  logical::unstable
  call stable_cumsum([1.e16_dp,1._dp,-1.e16_dp,1._dp,1.e16_dp,1._dp,-1.e16_dp,1._dp],prefix,unstable=unstable)
  print *,'Double-precision prefix:',prefix
  print *,'Final value differs from reference sum:',unstable
  x(1,:)=[1,2,3];x(2,:)=[4,5,6]
  call stable_cumsum(x,columns,axis=0)
  print *,'Column cumulative sums, last row:',columns(2,:)
end program
