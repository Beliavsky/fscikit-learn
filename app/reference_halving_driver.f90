! File-driven adapter for sklearn 1.6.1 successive-halving reference checks.
program reference_halving_driver
  use sklearn_common,only:dp
  use sklearn_search
  use sklearn_linear_model,only:ridge
  use sklearn_naive_bayes,only:gaussian_nb
  use sklearn_model_selection,only:kfold
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_negative_inf
  implicit none
  class(halving_grid_search_cv),allocatable::search
  type(ridge)::regressor
  type(gaussian_nb)::classifier
  type(kfold)::splitter
  type(parameter_value)::value
  character(1024)::filename
  integer::u,n,p,task,randomized,seed,minimum,maximum,mode,aggressive,candidates,refit,train,resource,cv,na,weighted
  integer::i,j,nitems
  real(dp)::factor
  real(dp),allocatable::x(:,:),y(:),ym(:,:),weights(:),alphas(:),prediction(:),matrix_prediction(:,:)
  integer,allocatable::labels(:),predicted(:)
  call get_command_argument(1,filename)
  if(trim(filename)=='--memory')then
    n=200000;p=2;task=0;randomized=0;seed=7;factor=3;minimum=12000;maximum=n
    mode=0;aggressive=0;candidates=0;refit=0;train=0;resource=0;cv=3;na=9;weighted=0
    allocate(x(n,p),y(n),weights(n),alphas(na))
    alphas=[.0001_dp,.01_dp,.1_dp,.5_dp,1._dp,3._dp,10._dp,30._dp,100._dp]
    do i=1,n
      x(i,:)=[real(mod(i,97),dp)/97,real(mod(i,11),dp)/11]
      y(i)=2*x(i,1)-.5_dp*x(i,2)+.01_dp*mod(i,7)
    end do
    weights=1
  else
  open(newunit=u,file=trim(filename),status='old',action='read')
  read(u,*)n,p,task,randomized,seed,factor,minimum,maximum,mode,aggressive,candidates,refit,train,resource,cv,na,weighted
  allocate(x(n,p),y(n),weights(n),alphas(na));read(u,*)alphas
  do i=1,n
    read(u,*)x(i,:),y(i),weights(i)
  end do
  close(u)
  end if
  if(randomized==1)then
    allocate(halving_random_search_cv::search)
    select type(search)
    type is(halving_random_search_cv);search%n_candidates=candidates
    end select
  else
    allocate(search)
  end if
  search%random_state=seed;search%factor=factor;search%min_resources=minimum;search%max_resources=maximum
  select case(mode)
  case(1);search%min_resources_mode='smallest'
  case(2);search%min_resources_mode='exhaust'
  end select
  search%aggressive_elimination=aggressive/=0;search%refit=refit/=0;search%return_train_score=train/=0
  search%cv=abs(cv)
  if(cv<0)then
    splitter%n_splits=abs(cv);search%cv_splits=splitter%split(n)
    do j=1,size(search%cv_splits)
      search%cv_splits(j)%train=search%cv_splits(j)%train(2:)
    end do
  end if
  if(task==1)then
    allocate(search%estimator,source=classifier);search%scoring='accuracy'
  else
    allocate(search%estimator,source=regressor);search%scoring='neg_mean_squared_error'
  end if
  if(task>=3)search%scorer_func=>special_score
  allocate(search%param_grid(1));nitems=2;if(resource/=0)nitems=1
  allocate(search%param_grid(1)%axes(nitems))
  if(resource==0)then
    search%param_grid(1)%axes(1)%name='alpha'
    if(task==1)search%param_grid(1)%axes(1)%name='var_smoothing'
    search%param_grid(1)%axes(1)%values=[(param(alphas(i)),i=1,na)]
    if(task/=1)then
      search%param_grid(1)%axes(2)%name='fit_intercept'
      search%param_grid(1)%axes(2)%values=[param(.true.),param(.false.)]
    else
      deallocate(search%param_grid(1)%axes)
      allocate(search%param_grid(1)%axes(1));search%param_grid(1)%axes(1)%name='var_smoothing'
      search%param_grid(1)%axes(1)%values=[(param(alphas(i)),i=1,na)]
    end if
  else
    search%resource='alpha'
    search%param_grid(1)%axes(1)%name='fit_intercept'
    search%param_grid(1)%axes(1)%values=[param(.true.),param(.false.)]
  end if
  if(weighted==0)weights=1
  if(task==1)then
    labels=int(y);call search%fit(x,labels,weights)
  else if(task==2)then
    allocate(ym(n,2));ym(:,1)=y;ym(:,2)=2*y+1
    call search%fit(x,ym,weights)
  else
    call search%fit(x,y,weights)
  end if
  write(*,*)search%n_iterations_,search%n_required_iterations_,search%n_possible_iterations_, &
    search%min_resources_,search%max_resources_,search%n_remaining_candidates_,search%best_index_,search%best_score_
  write(*,*)search%n_candidates_
  write(*,*)search%n_resources_
  write(*,*)size(search%cv_results_%params)
  do i=1,size(search%cv_results_%params)
    if(task==1)then
      value=search%cv_results_%params(i)%get('var_smoothing')
    else
      value=search%cv_results_%params(i)%get('alpha')
    end if
    j=1
    if(task/=1)then
      block
        type(parameter_value)::intercept
        intercept=search%cv_results_%params(i)%get('fit_intercept');j=merge(1,0,intercept%as_logical())
      end block
    end if
    write(*,*)search%cv_results_%iter(i),search%cv_results_%n_resources(i),value%as_real(),j, &
      search%cv_results_%mean_test_score(i,1),search%cv_results_%std_test_score(i,1), &
      search%cv_results_%rank_test_score(i,1),search%cv_results_%split_test_score(i,:,1)
    if(train/=0)write(*,*)search%cv_results_%split_train_score(i,:,1)
  end do
  if(refit/=0)then
    if(task==1)then
      predicted=search%predict_class(x);write(*,*)predicted
    else if(task==2)then
      matrix_prediction=search%predict_matrix(x);write(*,*)matrix_prediction
    else
      prediction=search%predict(x);write(*,*)prediction
    end if
  end if
contains
  real(dp) function special_score(model,x,yr,yi) result(score)
    class(*),intent(in)::model
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::yr(:)
    integer,optional,intent(in)::yi(:)
    score=-real(size(x,1),dp)
    if(task==4)return
    score=ieee_value(0._dp,ieee_quiet_nan)
    if(task==5)return
    select type(model)
    class is(ridge)
      select case(nint(model%alpha))
      case(1);score=ieee_value(0._dp,ieee_positive_inf)
      case(2);score=ieee_value(0._dp,ieee_negative_inf)
      case(3);score=1
      end select
    end select
  end function
end program
