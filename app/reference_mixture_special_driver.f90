program reference_mixture_special_driver
  use sklearn_common,only:dp
  use sklearn_mixture_special,only:mixture_gammaln,mixture_betaln
  implicit none
  real(dp)::a,b
  integer::ios
  do
    read(*,*,iostat=ios)a,b
    if(ios/=0)exit
    write(*,'(2(es26.17e3,1x))')mixture_gammaln(a),mixture_betaln(a,b)
  enddo
end program
