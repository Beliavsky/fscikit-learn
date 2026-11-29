program extmath_sign_density_example
  use sklearn,only:dp,svd_flip,density
  implicit none
  real(dp)::u(3,2),v(2,3)
  u(:,1)=[-.8_dp,-.6_dp,0._dp];u(:,2)=[.6_dp,-.8_dp,0._dp]
  v(1,:)=[-1._dp,0._dp,0._dp];v(2,:)=[0._dp,1._dp,0._dp]
  call svd_flip(u,v)
  print *,'Oriented first component:',u(:,1)
  print *,'Factor density:',density(u),density(v)
end program
