program test_gp_pairwise
  use sklearn,only:dp,gp_kernel,compound_covariance,compound_kernel,pairwise_covariance, &
    pairwise_kernels,white_covariance,constant_covariance,operator(+),operator(*),operator(**), &
    gaussian_process_regressor,gaussian_process_classifier,param,parameter_set
  use sklearn_common,only:require
  use sklearn_search_adapters,only:set_search_params
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  implicit none
  type(gp_kernel)::kernel,changed,white
  type(compound_kernel)::collection
  type(parameter_set)::settings
  type(gaussian_process_regressor)::reg
  type(gaussian_process_classifier)::clf
  real(dp)::x(6,2),y(6),q(3,2),theta(1),bounds(1,2)
  real(dp),allocatable::k(:,:),a(:,:),b(:,:),g(:,:,:),prediction(:),diag(:),probability(:,:),stack(:,:,:,:)
  integer::i
  character(32)::mode
  ! Preserve this fixture's optimizer configuration.
  clf%optimizer='none'
  reg%optimizer='none'
  do i=1,6
    x(i,:)=[sin(.3_dp*i),cos(.4_dp*i)];y(i)=sin(x(i,1))
  enddo
  q=x(:3,:)
  kernel=pairwise_covariance('rbf',gamma=.7_dp)
  call get_command_argument(1,mode)
  select case(mode)
  case('negative_gamma');kernel=pairwise_covariance('rbf',gamma=-1._dp);error stop 'negative gamma accepted'
  case('metric');kernel=pairwise_covariance('missing');k=kernel%matrix(x);error stop 'unknown metric accepted'
  case('negative_chi');kernel=pairwise_covariance('chi2');k=kernel%matrix(x);error stop 'negative chi input accepted'
  case('features');k=kernel%matrix(x,reshape([1._dp,2._dp,3._dp],[1,3]));error stop 'bad feature width accepted'
  case('precomputed_diag');kernel=pairwise_covariance('precomputed');diag=kernel%diag(x);error stop 'bad precomputed diagonal accepted'
  case('gamma_bounds');changed=kernel%with_parameter_bounds('gamma_bounds',reshape([2._dp,.2_dp],[1,2]));error stop 'reversed gamma bounds accepted'
  end select
  k=kernel%matrix(x);a=pairwise_kernels(x,metric='rbf',gamma=.7_dp)
  call require(all(k==a),'pairwise GP reuses public dispatch values')
  g=kernel%gradient(x);theta=kernel%theta()
  a=pairwise_kernels(x,metric='rbf',gamma=exp(theta(1)+1.e-10_dp))
  b=pairwise_kernels(x,metric='rbf',gamma=exp(theta(1)))
  call require(all(g(:,:,1)==(a-b)/1.e-10_dp),'Source forward difference uses transformed base gamma')
  changed=kernel%with_theta(log([.3_dp]));a=changed%matrix(x);b=kernel%matrix(x)
  call require(any(a/=b).and.all(kernel%theta()==theta),'with_theta owns hyperparameters')
  bounds=log(reshape([.02_dp,2._dp],[1,2]));changed=kernel%with_bounds(bounds)
  changed=changed%with_parameter_bounds('gamma_bounds',reshape([real(dp)::],[0,2]),fixed=.true.)
  g=changed%gradient(x);call require(size(g,3)==0,'fixed gamma has zero gradient channels')
  changed=changed%with_parameter_bounds('gamma_bounds',exp(bounds))
  call require(changed%n_dims()==1.and.all(changed%bounds()==bounds),'unfixed gamma bounds')
  white=white_covariance(.1_dp);changed=constant_covariance(1.2_dp)*kernel+white
  a=changed%matrix(x);b=kernel%matrix(x)
  do i=1,6
    b(i,i)=b(i,i)+.1_dp/1.2_dp
  enddo
  call require(maxval(abs(a-1.2_dp*b))<1.e-15_dp,'pairwise GP expression composition')
  call require(kernel%is_stationary().and.kernel%requires_vector_input(),'rbf pairwise metadata')
  changed=pairwise_covariance('laplacian');call require(.not.changed%is_stationary(),'Source only rbf pairwise metadata is stationary')
  changed=pairwise_covariance(custom_kernel,gamma=.7_dp)
  a=changed%matrix(x,q);b=kernel%matrix(x,q)
  call require(maxval(abs(a-b))<1.e-15_dp,'borrowed gamma-aware row callback')
  reg%kernel=kernel;reg%alpha=.1_dp;call reg%fit(x,y);prediction=reg%predict(q)
  call require(size(prediction)==3,'pairwise GPR fit and prediction')
  allocate(settings%items(2));settings%items(1)%name='kernel__gamma';settings%items(1)%value=param(.3_dp)
  settings%items(2)%name='kernel__metric';settings%items(2)%value=param('linear');call set_search_params(reg,settings)
  a=reg%kernel%matrix(x);b=pairwise_kernels(x,metric='linear')
  call require(all(a==b).and..not.reg%kernel%is_stationary(),'text/numeric pairwise search updates')
  clf%kernel=kernel;call clf%fit(x,[0,0,0,1,1,1]);probability=clf%predict_proba(q)
  call require(all(probability>=0).and.all(probability<=1),'pairwise GPC probability fit')
  clf%kernel=pairwise_covariance('linear');call clf%fit(x,[0,0,0,1,1,1])
  probability=clf%predict_proba(reshape([0._dp,0._dp],[1,2]))
  call require(all(ieee_is_nan(probability)),'Source zero predictive variance has quiet NaN probabilities')
  collection=compound_covariance([kernel,white]);stack=collection%gradient(x)
  call require(all(shape(stack)==[6,6,1,2]),'pairwise leaf in CompoundKernel')
  print *,'PairwiseKernel: PASS'
contains
  function custom_kernel(a,b,gamma)result(value)
    real(dp),intent(in)::a(:),b(:),gamma
    real(dp)::value
    value=exp(-gamma*sum((a-b)**2))
  end function
end program
