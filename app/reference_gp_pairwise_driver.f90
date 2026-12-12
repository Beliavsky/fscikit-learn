program reference_gp_pairwise_driver
  use sklearn_common,only:dp
  use sklearn_gp_kernels
  use sklearn_gp_pairwise
  use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
  use sklearn_parameter_space,only:param,parameter_set
  use sklearn_search_adapters,only:set_search_params
  implicit none
  type(gp_kernel)::leaf,kernel,trial
  type(gaussian_process_regressor)::reg
  type(gaussian_process_classifier)::clf
  type(parameter_set)::settings
  real(dp),allocatable::x(:,:),q(:,:),target(:),k(:,:),cross(:,:),diag(:),theta(:),bounds(:,:),gradient(:,:,:)
  real(dp),allocatable::raw(:,:),f0(:,:),f1(:,:),rawgrad(:,:,:),prediction(:),sd(:),prob(:,:)
  integer,allocatable::labels(:),predicted(:)
  integer::input,output,n,p,m,qp,metric,fixed,expression,operation,update,i
  real(dp)::gamma,degree,coef0,t,g0,g1,likelihood
  character(1024)::path
  character(16),parameter::metrics(*)=[character(16)::'linear','rbf','poly','polynomial','sigmoid','cosine', &
    'laplacian','additive_chi2','chi2','precomputed','callback']
  ! Preserve this fixture's optimizer configuration.
  clf%optimizer='none'
  reg%optimizer='none'
  call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
  read(input,*)n,p,m,qp,metric,fixed,expression,operation,update,gamma,degree,coef0
  allocate(x(n,p),q(m,qp),target(n),labels(n));read(input,*)x;read(input,*)q;read(input,*)target;read(input,*)labels
  if(metric==10)then
    leaf=pairwise_covariance(custom_kernel,gamma,fixed==1)
  else
    leaf=pairwise_covariance(trim(metrics(metric+1)),gamma,fixed==1,degree,coef0)
  endif
  if(update>0)then
    reg%kernel=leaf;allocate(settings%items(1))
    select case(update)
    case(1);settings%items(1)%name='kernel__gamma';settings%items(1)%value=param(.3_dp)
    case(2);settings%items(1)%name='kernel__gamma_bounds';settings%items(1)%value=param('fixed')
    case(3);settings%items(1)%name='kernel__metric';settings%items(1)%value=param('linear')
    case(4);settings%items(1)%name='kernel__gamma_bounds';settings%items(1)%value=param([.02_dp,2._dp])
    end select
    call set_search_params(reg,settings);leaf=reg%kernel
  endif
  kernel=leaf
  select case(expression)
  case(1);kernel=constant_covariance(1.3_dp)*leaf+white_covariance(.03_dp)
  case(2);kernel=leaf**2
  case(3);kernel=constant_covariance(1.3_dp)+leaf
  end select
  theta=kernel%theta();bounds=kernel%bounds();allocate(prediction(0),sd(0),prob(0,0));likelihood=0
  if(operation==4)then
    diag=kernel%diag(x);allocate(k(0,0),cross(0,0),gradient(0,0,0),raw(0,0),f0(0,0),f1(0,0),rawgrad(0,0,0))
  else
    k=kernel%matrix(x);cross=kernel%matrix(x,q);gradient=kernel%gradient(x)
    if(operation==3)then
      allocate(diag(0))
    else
      diag=kernel%diag(x)
    endif
    raw=leaf%matrix(x);rawgrad=leaf%gradient(x)
    trial=leaf
    if(leaf%n_dims()==0)then
      g0=gamma
      if(update==1)g0=.3_dp
      if(g0>0)then
        t=log(g0);g0=exp(t);g1=exp(t+1.e-10_dp)
      else
        g1=0
      endif
    else
      block
        real(dp),allocatable::point(:)
        point=leaf%theta();t=point(1);g0=exp(t);g1=exp(t+1.e-10_dp)
      end block
    endif
    trial=leaf%with_parameter('gamma',[g0]);f0=trial%matrix(x)
    trial=leaf%with_parameter('gamma',[g1]);f1=trial%matrix(x)
    if(operation==1)then
      reg%kernel=kernel;reg%alpha=.1_dp;call reg%fit(x,target)
      prediction=reg%predict(q);sd=reg%predict_std(q);likelihood=reg%log_marginal_likelihood_
    else if(operation==2)then
      clf%kernel=kernel;call clf%fit(x,labels);predicted=clf%predict(q)
      prediction=real(predicted,dp);prob=clf%predict_proba(q);likelihood=clf%log_marginal_likelihood_
    endif
  endif
  write(output,*)n,m,size(theta),size(rawgrad,3),merge(1,0,kernel%is_stationary()),merge(1,0,kernel%requires_vector_input())
  write(output,'(*(es25.16e3,1x))')k
  write(output,'(*(es25.16e3,1x))')cross
  write(output,'(*(es25.16e3,1x))')diag
  write(output,'(*(es25.16e3,1x))')theta
  write(output,'(*(es25.16e3,1x))')bounds
  write(output,'(*(es25.16e3,1x))')gradient
  write(output,'(*(es25.16e3,1x))')raw
  write(output,'(*(es25.16e3,1x))')f0
  write(output,'(*(es25.16e3,1x))')f1
  write(output,'(*(es25.16e3,1x))')rawgrad
  write(output,'(*(es25.16e3,1x))')prediction
  write(output,'(*(es25.16e3,1x))')sd
  write(output,'(*(es25.16e3,1x))')prob
  write(output,'(*(es25.16e3,1x))')likelihood
  close(input);close(output)
contains
  function custom_kernel(a,b,gamma)result(value)
    real(dp),intent(in)::a(:),b(:),gamma
    real(dp)::value
    value=exp(-gamma*sum((a-b)**2))+.2_dp*sum(a*b)
  end function
end program
