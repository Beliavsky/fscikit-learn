program safe_square_example
  use sklearn,only:safe_sqr,safe_sqr_inplace,dp
  implicit none
  real(dp)::x(3)=[-2._dp,0._dp,3._dp]
  real(dp),allocatable::y(:)
  y=safe_sqr(x)
  print *,'Owned squares:',y
  call safe_sqr_inplace(x)
  print *,'In-place squares:',x
end program
