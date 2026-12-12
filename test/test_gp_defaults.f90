program test_gp_defaults
  use sklearn,only:dp,gaussian_process_regressor,gaussian_process_classifier,gp_kernel, &
    rbf_covariance,white_covariance,operator(+)
  use sklearn_common,only:require
  implicit none
  type(gaussian_process_regressor)::reg,explicit_reg,fixed_reg,none_reg
  type(gaussian_process_classifier)::clf,explicit_clf,fixed_clf,none_clf
  type(gp_kernel)::kernel
  real(dp)::x(12,1),y(12),q(3,1)
  real(dp),allocatable::theta(:),a(:,:),b(:,:)
  integer::i
  character(32)::mode
  call require(reg%optimizer=='fmin_l_bfgs_b'.and.clf%optimizer=='fmin_l_bfgs_b','GP constructor optimizer defaults match sklearn')
  do i=1,12
    x(i,1)=-3+6*real(i-1,dp)/11;y(i)=sin(x(i,1))
  enddo
  q(:,1)=[-1.2_dp,.2_dp,1.4_dp]
  kernel=rbf_covariance(.7_dp);kernel=kernel%with_bounds(log(reshape([.2_dp,2._dp],[1,2])))
  reg%kernel=kernel;reg%alpha=.05_dp;clf%kernel=kernel
  call get_command_argument(1,mode)
  select case(mode)
  case('reg_optimizer');reg%optimizer='missing';call reg%fit(x,y);error stop 'bad optimizer accepted'
  case('clf_optimizer');clf%optimizer='missing';call clf%fit(x,merge(1,0,x(:,1)>0));error stop 'bad optimizer accepted'
  case('reg_restart');reg%n_restarts_optimizer=-1;call reg%fit(x,y);error stop 'bad restart accepted'
  case('clf_restart');clf%n_restarts_optimizer=-1;call clf%fit(x,merge(1,0,x(:,1)>0));error stop 'bad restart accepted'
  end select
  explicit_reg=reg;explicit_reg%optimizer='fmin_l_bfgs_b';fixed_reg=reg;fixed_reg%optimizer='none'
  call reg%fit(x,y);call explicit_reg%fit(x,y);call fixed_reg%fit(x,y)
  call require(reg%n_optimization_runs_==1.and.reg%n_function_evaluations_>0,'omitted GPR optimizer actually learns active parameters')
  call require(all(reg%kernel_%theta()==explicit_reg%kernel_%theta()).and.all(reg%predict(q)==explicit_reg%predict(q)), &
    'default and explicit GPR optimizers agree')
  call require(all(fixed_reg%kernel_%theta()==kernel%theta()).and.fixed_reg%n_optimization_runs_==0,'explicit none preserves GPR kernel')
  call require(maxval(abs(reg%kernel_%theta()-kernel%theta()))>1.e-3_dp,'default GPR optimizer changes the initial kernel')
  explicit_clf=clf;explicit_clf%optimizer='fmin_l_bfgs_b';fixed_clf=clf;fixed_clf%optimizer='none'
  call clf%fit(x,merge(1,0,x(:,1)>0));call explicit_clf%fit(x,merge(1,0,x(:,1)>0));call fixed_clf%fit(x,merge(1,0,x(:,1)>0))
  a=clf%predict_proba(q);b=explicit_clf%predict_proba(q)
  call require(clf%n_optimization_runs_==1.and.all(a==b),'default GPC optimizer actually learns and matches explicit selection')
  call require(all(fixed_clf%kernels_(1)%theta()==kernel%theta()).and.fixed_clf%n_optimization_runs_==0,'explicit none preserves GPC kernel')
  call none_reg%fit(x,y);call none_clf%fit(x,merge(1,0,x(:,1)>0))
  call require(none_reg%kernel_%n_dims()==0.and.none_reg%n_optimization_runs_==0,'omitted GPR kernel remains fixed')
  call require(none_clf%kernels_(1)%n_dims()==0.and.none_clf%n_optimization_runs_==0,'omitted GPC kernel remains fixed')
  print *,'Gaussian-process constructor defaults: PASS'
end program
