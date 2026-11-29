program hist_adapters_invalid_driver
  use sklearn_common,only:dp
  use sklearn_hist_gradient_boosting
  use sklearn_search_adapters,only:set_search_params
  use sklearn_parameter_space
  use sklearn_validation,only:cross_val_predict,cross_validation_options
  implicit none
  type(hist_gradient_boosting_regressor)::reg
  type(hist_gradient_boosting_classifier)::clf
  type(parameter_set)::parameters
  type(parameter_grid)::grid
  type(parameter_set),allocatable::candidates(:)
  type(cross_validation_options)::options
  real(dp)::x(24,2),y(24)
  real(dp),allocatable::output(:,:)
  integer::i,labels(24)
  character(40)::name
  call get_command_argument(1,name)
  x(:,1)=real([(i,i=1,24)],dp);x(:,2)=0;y=x(:,1);labels=mod([(i,i=1,24)],2)
  reg%max_iter=1;clf%max_iter=1
  allocate(parameters%items(1));parameters%items(1)%name='max_depth';parameters%items(1)%value=param(2)
  select case(trim(name))
  case('unknown');parameters%items(1)%name='unknown_parameter'
  case('early_text');parameters%items(1)%name='early_stopping';parameters%items(1)%value=param('yes')
  case('early_integer');parameters%items(1)%name='early_stopping';parameters%items(1)%value=param(1)
  case('validation_text');parameters%items(1)%name='validation_fraction';parameters%items(1)%value=param('none')
  case('depth_real');parameters%items(1)%value=param(2._dp)
  case('depth_zero');parameters%items(1)%value=param(0)
  case('leaves_zero');parameters%items(1)%name='max_leaf_nodes';parameters%items(1)%value=param(0)
  case('validation_zero');parameters%items(1)%name='validation_fraction';parameters%items(1)%value=param(0._dp)
  case('validation_count_zero');parameters%items(1)%name='validation_fraction';parameters%items(1)%value=param(0)
  case('loss');parameters%items(1)%name='loss';parameters%items(1)%value=param('unknown')
  case('scoring');reg%early_stopping=.true.;parameters%items(1)%name='scoring';parameters%items(1)%value=param('unknown')
  case('categorical');parameters%items(1)%name='categorical_features';parameters%items(1)%value=param('bad')
  case('loss_none');parameters%items(1)%name='loss';parameters%items(1)%value=param()
  case('random_none');parameters%items(1)%name='random_state';parameters%items(1)%value=param()
  case('monotonic');parameters%items(1)%name='monotonic_cst';parameters%items(1)%value=param('bad')
  case('max_features');parameters%items(1)%name='max_features';parameters%items(1)%value=param('sqrt')
  case('cv_log_proba')
    options%cv=3;options%method='predict_log_proba';output=cross_val_predict(clf,x,labels,options)
    error stop 'unavailable log probabilities returned'
  case('kind')
    allocate(grid%axes(1));grid%axes(1)%name='max_depth';allocate(grid%axes(1)%values(1))
    grid%axes(1)%values(1)%kind=6;candidates=grid%enumerate()
    error stop 'invalid parameter kind returned'
  end select
  call set_search_params(reg,parameters)
  call reg%fit(x,y)
  error stop 'invalid case unexpectedly returned'
end program
