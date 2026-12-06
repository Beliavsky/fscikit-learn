program gp_callable_optimizer
  use sklearn,only:dp,gaussian_process_regressor,constant_covariance,rbf_covariance,operator(*)
  use sklearn_gp_optimizer_interfaces,only:gp_objective
  implicit none
  type(gaussian_process_regressor)::model
  real(dp)::x(12,1),y(12),query(3,1)
  integer::i
  do i=1,12
    x(i,1)=real(i-1,dp)/3
  end do
  y=sin(x(:,1));query(:,1)=[.5_dp,1.5_dp,2.5_dp]
  model%kernel=constant_covariance(1._dp)*rbf_covariance(.8_dp)
  model%alpha=.01_dp;model%optimizer='callable';model%optimizer_function=>gradient_descent
  call model%fit(x,y)
  print '(a,3f12.7)','Callable GP predictions:',model%predict(query)
contains
  subroutine gradient_descent(objective,initial_theta,bounds,theta_opt,minimum)
    procedure(gp_objective)::objective
    real(dp),intent(in)::initial_theta(:),bounds(:,:)
    real(dp),allocatable,intent(out)::theta_opt(:)
    real(dp),intent(out)::minimum
    real(dp),allocatable::gradient(:),candidate(:)
    real(dp)::value,step
    integer::iteration,backtrack
    theta_opt=initial_theta
    do iteration=1,40
      call objective(theta_opt,minimum,gradient)
      if(maxval(abs(gradient))<1.e-5_dp)exit
      step=.1_dp
      do backtrack=1,20
        candidate=max(bounds(:,1),min(bounds(:,2),theta_opt-step*gradient))
        call objective(candidate,value)
        if(value<minimum)exit
        step=step/2
      end do
      if(value>=minimum)exit
      theta_opt=candidate
    end do
    call objective(theta_opt,minimum)
  end subroutine
end program
