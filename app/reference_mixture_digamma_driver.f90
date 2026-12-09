program reference_mixture_digamma_driver
  use sklearn_common,only:dp
  use sklearn_mixture_special,only:mixture_digamma
  implicit none
  real(dp)::x
  integer::ios
  do
    read(*,*,iostat=ios)x
    if(ios/=0)exit
    write(*,'(es26.17e3)')mixture_digamma(x)
  enddo
end program
