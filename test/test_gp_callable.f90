program test_gp_callable
  use sklearn_common,only:dp,require
  use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
  use sklearn_gp_kernels,only:gp_kernel,constant_covariance,rbf_covariance,operator(*)
  use sklearn_gp_optimizer_interfaces,only:gp_objective
  implicit none
  type(gaussian_process_regressor)::reg,copy
  type(gaussian_process_classifier)::classifier,ccopy
  type(gp_kernel)::kernel
  real(dp)::x(8,1),y(8),q(2,1),bounds(2,2)
  real(dp),allocatable::prediction(:),probability(:,:)
  integer::labels(8),i,calls=0,evaluations=0,mode=0
  character(32)::argument
  ! Preserve this fixture's optimizer configuration.
  ccopy%optimizer='none'
  classifier%optimizer='none'
  copy%optimizer='none'
  reg%optimizer='none'
  do i=1,8
    x(i,1)=real(i-4,dp)/4
  end do
  y=sin(x(:,1));labels=merge(11,-7,x(:,1)>0);q(:,1)=[-.4_dp,.4_dp]
  kernel=constant_covariance(1.1_dp)*rbf_covariance(.8_dp)
  bounds(:,1)=log(.5_dp);bounds(:,2)=log(1.5_dp);kernel=kernel%with_bounds(bounds)
  reg%kernel=kernel;reg%alpha=.1_dp;reg%optimizer='callable';reg%optimizer_function=>optimizer
  classifier%kernel=kernel;classifier%optimizer='callable';classifier%optimizer_function=>optimizer
  call get_command_argument(1,argument)
  select case(trim(argument))
  case('unset_reg');nullify(reg%optimizer_function);call reg%fit(x,y);error stop 'missing rejection'
  case('unset_classifier');nullify(classifier%optimizer_function);call classifier%fit(x,labels);error stop 'missing rejection'
  case('unallocated_reg');mode=2;call reg%fit(x,y);error stop 'missing rejection'
  case('unallocated_classifier');mode=2;call classifier%fit(x,labels);error stop 'missing rejection'
  case('shape_reg');mode=3;call reg%fit(x,y);error stop 'missing rejection'
  case('shape_classifier');mode=3;call classifier%fit(x,labels);error stop 'missing rejection'
  end select
  reg%n_restarts_optimizer=2;call reg%fit(x,y)
  call require(calls==3.and.evaluations==6,'GPR callback restart and objective counts')
  call require(reg%n_function_evaluations_==6.and.reg%n_optimizer_iter_==0,'GPR records callback evaluations')
  call require(.not.reg%optimizer_status_available_.and..not.reg%converged_,'GPR custom convergence is unknown')
  prediction=reg%predict(q);copy=reg
  call require(associated(copy%optimizer_function),'GPR assignment retains optimizer callback')
  call require(all(copy%predict(q)==prediction),'GPR assignment retains posterior')
  calls=0;evaluations=0;mode=1;copy%n_restarts_optimizer=0;call copy%fit(x,y)
  call require(calls==1.and.copy%n_function_evaluations_==0,'GPR callback can skip objective evaluation')
  call require(maxval(abs(copy%kernel_%theta()-kernel%theta()-.1_dp))<1.e-14_dp,'GPR accepts unevaluated return point')
  call require(copy%log_marginal_likelihood_==-17._dp,'GPR retains optimizer supplied minimum')
  calls=0;mode=0;classifier%n_restarts_optimizer=1;call classifier%fit(x,labels)
  call require(calls==2.and.all(classifier%n_function_evaluations_==4),'GPC callback restart/evaluation counts')
  call require(.not.any(classifier%optimizer_status_available_),'GPC custom convergence is unknown')
  probability=classifier%predict_proba(q);ccopy=classifier
  call require(associated(ccopy%optimizer_function),'GPC assignment retains optimizer callback')
  call require(all(ccopy%predict_proba(q)==probability),'GPC assignment retains posterior')
  calls=0;mode=1;ccopy%n_restarts_optimizer=0;call ccopy%fit(x,labels)
  call require(calls==1.and.all(ccopy%n_function_evaluations_==0),'GPC callback can skip objective evaluation')
  call require(maxval(abs(ccopy%kernels_(1)%theta()-kernel%theta()-.1_dp))<1.e-14_dp,'GPC accepts unevaluated return point')
  call require(ccopy%log_marginal_likelihood_==-17._dp,'GPC retains optimizer supplied minimum')
  calls=0;reg%kernel=constant_covariance(1.1_dp,fixed=.true.)*rbf_covariance(.8_dp,fixed=.true.)
  classifier%kernel=reg%kernel;call reg%fit(x,y);call classifier%fit(x,labels)
  call require(calls==0,'Fixed kernels bypass optimizer callbacks')
  call require(.not.reg%optimizer_status_available_.and..not.any(classifier%optimizer_status_available_), &
    'Fixed kernels have no optimizer convergence status')
  print *, 'Callable GP optimizer lifecycle: PASS'
contains
  subroutine optimizer(objective,initial_theta,limits,theta_opt,minimum)
    procedure(gp_objective)::objective
    real(dp),intent(in)::initial_theta(:),limits(:,:)
    real(dp),allocatable,intent(out)::theta_opt(:)
    real(dp),intent(out)::minimum
    real(dp),allocatable::gradient(:)
    real(dp)::scalar
    calls=calls+1
    call require(size(limits,1)==size(initial_theta).and.size(limits,2)==2,'Callback log bounds shape')
    if(mode==2)return
    if(mode==3)then
      allocate(theta_opt(size(initial_theta)+1));theta_opt=0;minimum=0;return
    end if
    theta_opt=initial_theta
    if(mode==1)then
      theta_opt=initial_theta+.1_dp;minimum=17;return
    end if
    call objective(initial_theta,minimum,gradient);call objective(initial_theta,scalar)
    evaluations=evaluations+2
    call require(size(gradient)==size(initial_theta),'Callback objective returns gradient')
    call require(abs(minimum-scalar)<1.e-10_dp,'Scalar and gradient objective values agree')
  end subroutine
end program
