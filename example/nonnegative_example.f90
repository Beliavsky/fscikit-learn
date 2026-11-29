program nonnegative_example
  use sklearn,only:make_nonnegative,dp
  implicit none
  real(dp)::x(3)=[-2._dp,0._dp,3._dp]
  class(*),allocatable::y(:)
  call make_nonnegative(x,y)
  select type(y)
  type is(real(dp));print *,'Shifted values:',y
  end select
end program
