program test_logistic_lbfgs
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_from_dense
  use sklearn_logistic_lbfgs,only:logistic_loss_gradient,logistic_lbfgs_solve
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp)::x(19,4),weight(19),point(3,5),gradient(3,5),other(3,5),trial(3,5),g2(3,5)
  real(dp)::loss,other_loss,left,right,h
  integer::target(19),i,j,k,iterations
  logical::converged,flag
  character(128)::message
  do i=1,19
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,4),dp),0._dp]
    target(i)=mod(i,3);weight(i)=.2_dp+.1_dp*i
  end do
  point=.03_dp
  call logistic_loss_gradient(point,target,weight,.13_dp,loss,gradient,dense=x)
  call logistic_loss_gradient(point,target,weight,.13_dp,other_loss,other,sparse=csr_from_dense(x))
  call require(abs(loss-other_loss)<1.e-13_dp.and.maxval(abs(gradient-other))<1.e-13_dp,'logistic dense/CSR objective gradient')
  h=1.e-5_dp
  do j=1,5
    do k=1,3
      trial=point;trial(k,j)=trial(k,j)+h
      call logistic_loss_gradient(trial,target,weight,.13_dp,right,g2,dense=x)
      trial=point;trial(k,j)=trial(k,j)-h
      call logistic_loss_gradient(trial,target,weight,.13_dp,left,g2,dense=x)
      call require(abs((right-left)/(2*h)-gradient(k,j))<1.e-9_dp,'multinomial logistic independent finite difference')
    end do
  end do
  call logistic_lbfgs_solve(point,target,weight,.13_dp,1.e-9_dp,200,iterations,converged,message,dense=x)
  call logistic_loss_gradient(point,target,weight,.13_dp,loss,gradient,dense=x)
  call require(converged.and.maxval(abs(gradient))<1.e-6_dp,'multinomial logistic stationary fit')
  target=mod([(i,i=1,19)],2);point=0
  call logistic_loss_gradient(point(:1,:),target,weight,.13_dp,loss,gradient(:1,:),dense=x)
  do j=1,5
    trial=point;trial(1,j)=h
    call logistic_loss_gradient(trial(:1,:),target,weight,.13_dp,right,g2(:1,:),dense=x)
    trial=point;trial(1,j)=-h
    call logistic_loss_gradient(trial(:1,:),target,weight,.13_dp,left,g2(:1,:),dense=x)
    call require(abs((right-left)/(2*h)-gradient(1,j))<1.e-9_dp,'binary logistic independent finite difference')
  end do
  call logistic_lbfgs_solve(point(:1,:),target,weight,.13_dp,1.e-9_dp,200,iterations,converged,message,sparse=csr_from_dense(x))
  call logistic_loss_gradient(point(:1,:),target,weight,.13_dp,loss,gradient(:1,:),dense=x)
  call require(converged.and.maxval(abs(gradient(:1,:)))<1.e-6_dp,'binary logistic stationary CSR fit')
  call ieee_set_flag(ieee_underflow,.true.)
  point=1000
  call logistic_loss_gradient(point(:1,:),target,weight,.13_dp,loss,gradient(:1,:),dense=x)
  call ieee_get_flag(ieee_underflow,flag)
  call require(flag,'logistic objective preserves incoming IEEE flags')
  call ieee_set_flag(ieee_underflow,.false.)
  print *,'Logistic L-BFGS loss, gradient, dense/CSR stationarity and IEEE state: PASS'
end program
