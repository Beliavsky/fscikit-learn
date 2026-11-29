program fast_logdet_example
  use sklearn,only:dp,fast_logdet
  implicit none
  real(dp)::a(2,2)
  a(1,:)=[5._dp,1._dp];a(2,:)=[2._dp,8._dp]
  print *,'Log determinant:',fast_logdet(a)
  a=0;a(1,1)=1.e200_dp;a(2,2)=1.e200_dp
  print *,'Log determinant with overflowing raw product:',fast_logdet(a)
end program
