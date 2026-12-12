program reference_gp_defaults_driver
  use sklearn_common,only:dp
  use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
  use sklearn_gp_kernels
  use sklearn_gp_pairwise,only:pairwise_covariance
  implicit none
  type(gaussian_process_regressor)::reg
  type(gaussian_process_classifier)::clf
  type(gp_kernel)::kernel,part
  real(dp),allocatable::x(:,:),q(:,:),y(:,:),theta(:,:),bounds(:,:),matrices(:,:,:),prediction(:,:),std(:,:),cov(:,:,:),prob(:,:)
  integer,allocatable::labels(:),classes(:),predicted(:)
  integer::input,output,n,p,m,family,code,opt,restarts,seed,heads,d,i,runs,is_default,outputs
  real(dp)::likelihood
  character(1024)::path
  call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
  read(input,*)n,p,m,family,code,opt,restarts,seed
  outputs=1;if(family==3)outputs=2
  allocate(x(n,p),q(m,p),y(n,outputs),labels(n));read(input,*)x;read(input,*)q;read(input,*)y;read(input,*)labels
  select case(code)
  case(1);kernel=rbf_covariance(.7_dp);kernel=kernel%with_bounds(log(reshape([.2_dp,2._dp],[1,2])))
  case(2)
    kernel=constant_covariance(1.3_dp)*rbf_covariance(.7_dp)+white_covariance(.05_dp)
    kernel=kernel%with_bounds(log(reshape([.2_dp,.2_dp,.005_dp,4._dp,2._dp,.3_dp],[3,2])))
  case(3);kernel=constant_covariance(1.3_dp,.true.)*rbf_covariance(.7_dp,.true.)
  case(4);kernel=matern_covariance(spread(.7_dp,1,p),1.5_dp);allocate(bounds(p,2));bounds(:,1)=log(.2_dp);bounds(:,2)=log(2._dp);kernel=kernel%with_bounds(bounds);deallocate(bounds)
  case(5);kernel=pairwise_covariance('rbf',gamma=.7_dp);kernel=kernel%with_bounds(log(reshape([.2_dp,2._dp],[1,2])))
  case(6);kernel=dot_product_covariance(.7_dp)+white_covariance(.05_dp);kernel=kernel%with_bounds(log(reshape([.2_dp,.005_dp,2._dp,.3_dp],[2,2])))
  end select
  allocate(std(0,0),cov(0,0,0),prob(0,0),classes(0))
  if(family/=2)then
    if(code>0)then
      reg%kernel=kernel;reg%alpha=.05_dp;reg%normalize_y=seed==42
    endif
    if(opt==0)reg%optimizer='none'
    if(opt==1)reg%optimizer='fmin_l_bfgs_b'
    reg%random_state=seed;reg%n_restarts_optimizer=restarts;call reg%fit(x,y)
    heads=1;d=reg%kernel_%n_dims();allocate(theta(d,1),matrices(n,n,1))
    theta(:,1)=reg%kernel_%theta();bounds=reg%kernel_%bounds();matrices(:,:,1)=reg%kernel_%matrix(x)
    prediction=reg%predict_multi(q);std=reg%predict_std_multi(q);cov=reg%predict_cov_multi(q);likelihood=reg%log_marginal_likelihood_
    runs=reg%n_optimization_runs_;is_default=merge(1,0,reg%optimizer=='fmin_l_bfgs_b')
  else
    if(code>0)clf%kernel=kernel
    if(opt==0)clf%optimizer='none'
    if(opt==1)clf%optimizer='fmin_l_bfgs_b'
    clf%random_state=seed;clf%n_restarts_optimizer=restarts;call clf%fit(x,labels)
    heads=size(clf%kernels_);d=clf%kernels_(1)%n_dims();allocate(theta(d,heads),matrices(n,n,heads))
    do i=1,heads
      theta(:,i)=clf%kernels_(i)%theta();matrices(:,:,i)=clf%kernels_(i)%matrix(x)
    enddo
    bounds=clf%kernels_(1)%bounds();predicted=clf%predict(q);prediction=reshape(real(predicted,dp),[m,1]);prob=clf%predict_proba(q)
    classes=clf%classes_;likelihood=clf%log_marginal_likelihood_;runs=clf%n_optimization_runs_
    is_default=merge(1,0,clf%optimizer=='fmin_l_bfgs_b')
  endif
  write(output,*)n,m,d,heads,size(classes),runs,is_default,outputs
  write(output,'(*(es25.16e3,1x))')theta
  write(output,'(*(es25.16e3,1x))')bounds
  write(output,'(*(es25.16e3,1x))')matrices
  write(output,'(*(es25.16e3,1x))')prediction
  write(output,'(*(es25.16e3,1x))')std
  write(output,'(*(es25.16e3,1x))')cov
  write(output,'(*(es25.16e3,1x))')prob
  write(output,*)classes
  write(output,'(es25.16e3)')likelihood
  close(input);close(output)
end program
