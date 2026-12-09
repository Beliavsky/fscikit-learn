program test_mixture_precision
  use sklearn_common,only:dp,require
  use sklearn_mixture_precision,only:mixture_cholesky_factor,mixture_precision_factor
  implicit none
  real(dp)::a(2,2),l(2,2),pc(2,2),p(2,2),identity(2,2)
  integer::info
  a=reshape([4._dp,2._dp,2._dp,5._dp],[2,2]);identity=0;identity(1,1)=1;identity(2,2)=1
  call mixture_cholesky_factor(a,l,info)
  call require(info==0.and.all(l==reshape([2._dp,1._dp,0._dp,2._dp],[2,2])),'Cholesky independent identity')
  call mixture_precision_factor(a,pc,p,info)
  call require(info==0.and.all(pc==reshape([.5_dp,0._dp,-.25_dp,.5_dp],[2,2])),'precision Cholesky identity')
  call require(maxval(abs(matmul(a,p)-identity))<1.e-15_dp,'precision inverse residual')
  a(1,1)=-1
  call mixture_precision_factor(a,pc,p,info)
  call require(info==1,'non-positive leading pivot is reported')
  print *,'Mixture precision native passed'
end program
