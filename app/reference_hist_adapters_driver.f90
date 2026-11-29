program reference_hist_adapters_driver
  use sklearn_common,only:dp
  use sklearn_hist_gradient_boosting
  use sklearn_pipeline,only:pipeline
  use sklearn_preprocessing,only:standard_scaler,simple_imputer
  use sklearn_search
  use sklearn_search_adapters,only:fit_search_native,search_regression,search_labels,search_probabilities,search_decisions
  use sklearn_validation,only:cross_validate,cross_val_predict,cross_validation_options,cross_validation_result
  implicit none
  type(hist_gradient_boosting_regressor)::reg
  type(hist_gradient_boosting_classifier)::clf
  type(pipeline)::chain
  type(standard_scaler)::scaler
  type(simple_imputer)::imputer
  type(cross_validation_options)::options
  type(cross_validation_result)::cv
  type(grid_search_cv)::grid
  type(randomized_search_cv)::random
  type(parameter_value)::value
  class(*),allocatable::estimator
  real(dp),allocatable::x(:,:),q(:,:),y(:),w(:),weights(:),response(:,:)
  integer,allocatable::labels(:),cat(:)
  integer::kind,operation,processor,n,p,m,weighted,prefit,seed,early,axis_kind,j,k,last
  character(32)::loss,meta_scoring,method,axis_name
  character(:),allocatable::prefix
  read(*,*)kind,operation,processor,n,p,m,weighted,prefit,seed,early,axis_kind
  read(*,*)loss,meta_scoring,method
  allocate(x(n,p),q(m,p),y(n),w(n),labels(n),cat(p))
  do j=1,n
    read(*,*)x(j,:)
  end do
  do j=1,m
    read(*,*)q(j,:)
  end do
  if(kind==0)then
    read(*,*)y
  else
    read(*,*)labels
  end if
  read(*,*)w
  read(*,*)cat
  reg%max_iter=5;clf%max_iter=5;reg%max_leaf_nodes=7;clf%max_leaf_nodes=7
  reg%max_depth=4;clf%max_depth=4;reg%min_samples_leaf=3;clf%min_samples_leaf=3
  reg%max_bins=15;clf%max_bins=15;reg%learning_rate=.2_dp;clf%learning_rate=.2_dp
  reg%l2_regularization=.3_dp;clf%l2_regularization=.3_dp;reg%max_features=.65_dp;clf%max_features=.65_dp
  reg%random_state=seed;clf%random_state=seed;reg%loss=loss;reg%quantile=.3_dp
  reg%validation_fraction=.2_dp;clf%validation_fraction=.2_dp
  reg%n_iter_no_change=3;clf%n_iter_no_change=3
  if(any(cat/=0))then
    reg%categorical_features=cat/=0;clf%categorical_features=cat/=0
  end if
  if(prefit==2)then
    allocate(reg%interaction_groups(2),clf%interaction_groups(2))
    reg%interaction_groups(1)%features=[1,2];reg%interaction_groups(2)%features=[2,3]
    clf%interaction_groups=reg%interaction_groups
    reg%monotonic_cst=[1,0,0]
    if(kind==1)clf%monotonic_cst=[1,0,0]
    if(kind==1)clf%class_weights=[.7_dp,1.3_dp]
    if(kind==2)clf%class_weights=[.7_dp,1.3_dp,2.1_dp]
    if(kind==3)clf%class_weights=[.7_dp]
  end if
  if(prefit/=0)then
    reg%max_iter=9;clf%max_iter=9
    if(kind==0)then
      call reg%fit(x,y,spread(1._dp,1,n))
    else
      call clf%fit(x,labels,spread(1._dp,1,n))
    end if
    reg%max_iter=5;clf%max_iter=5;reg%warm_start=.true.;clf%warm_start=.true.
  end if
  reg%early_stopping=early==1;clf%early_stopping=early==1
  if(early==1)then
    reg%scoring='default';clf%scoring='default'
  end if
  if(early==2)then
    reg%early_stopping_mode='auto';clf%early_stopping_mode='auto'
  end if
  if(kind==0)then
    allocate(estimator,source=reg)
  else
    allocate(estimator,source=clf)
  end if
  prefix=''
  if(processor>=0)then
    last=1;if(processor>0)last=2
    allocate(chain%steps(last));chain%steps(last)%name='hist';allocate(chain%steps(last)%model,source=estimator)
    if(processor>0)then
      chain%steps(1)%name='prepare'
      select case(processor)
      case(1);allocate(chain%steps(1)%model,source=scaler)
      case(2);allocate(chain%steps(1)%model,source=imputer)
      case(3);chain%steps(1)%action='passthrough'
      end select
    end if
    deallocate(estimator);allocate(estimator,source=chain);prefix='hist__'
  end if
  if(weighted/=0)weights=w
  options%cv=3;options%return_train_score=.true.;options%return_estimator=.true.;options%return_indices=.true.
  options%scoring=meta_scoring;options%method=method
  select case(operation)
  case(0)
    if(kind==0)then
      call fit_search_native(estimator,x,yr=y,sample_weight=weights)
    else
      call fit_search_native(estimator,x,yi=labels,sample_weight=weights)
    end if
    call emit_model(estimator)
  case(1)
    if(kind==0)then
      cv=cross_validate(estimator,x,y,options,weights)
    else
      cv=cross_validate(estimator,x,labels,options,weights)
    end if
    print '( *(es25.16e3,1x))',cv%test_score
    print '( *(es25.16e3,1x))',cv%train_score
    do j=1,3
      print *,cv%indices(j)%train
      print *,cv%indices(j)%test
      call emit_model(cv%estimators(j)%model)
    end do
  case(2)
    if(kind==0)then
      response=cross_val_predict(estimator,x,y,options,weights)
    else
      response=cross_val_predict(estimator,x,labels,options,weights)
    end if
    print *,shape(response)
    print '( *(es25.16e3,1x))',response
  case(3,4)
    allocate(grid%estimator,source=estimator);grid%cv=3;grid%scoring=meta_scoring;grid%return_train_score=.true.
    allocate(grid%param_grid(1));allocate(grid%param_grid(1)%axes(2))
    grid%param_grid(1)%axes(1)%name=prefix//'learning_rate'
    grid%param_grid(1)%axes(1)%values=[param(.1_dp),param(.35_dp)]
    select case(axis_kind)
    case(0)
      axis_name='max_depth';grid%param_grid(1)%axes(2)%values=[param(),param(2)]
    case(1)
      axis_name='validation_fraction';grid%param_grid(1)%axes(2)%values=[param(),param(.2_dp),param(5)]
    case(2)
      axis_name='scoring';grid%param_grid(1)%axes(2)%values=[param(),param('loss')]
    case(3)
      axis_name='max_leaf_nodes';grid%param_grid(1)%axes(2)%values=[param(),param(4)]
    case(4)
      axis_name='categorical_features';grid%param_grid(1)%axes(2)%values=[param()]
    case(5)
      axis_name='interaction_cst';grid%param_grid(1)%axes(2)%values=[param(),param('no_interactions')]
    case(6)
      axis_name='early_stopping';grid%param_grid(1)%axes(2)%values=[param(.false.),param('auto')]
    case(7)
      axis_name='class_weight';grid%param_grid(1)%axes(2)%values=[param(),param('balanced')]
    case(8)
      axis_name='scoring';grid%param_grid(1)%axes(2)%values=[param('loss'),param('unused_scorer')]
    end select
    grid%param_grid(1)%axes(2)%name=prefix//trim(axis_name)
    if(operation==3)then
      if(kind==0)then
        call grid%fit(x,y,weights)
      else
        call grid%fit(x,labels,weights)
      end if
      call emit_search(grid)
    else
      allocate(random%estimator,source=estimator);random%cv=3;random%scoring=meta_scoring
      random%return_train_score=.true.;random%param_grid=grid%param_grid;random%n_iter=3;random%random_state=seed
      if(kind==0)then
        call random%fit(x,y,weights)
      else
        call random%fit(x,labels,weights)
      end if
      call emit_search(random)
    end if
  end select
  call original_iterations(estimator)
contains
  recursive subroutine original_iterations(model)
    class(*),intent(in)::model
    select type(model)
    type is(pipeline);call original_iterations(model%steps(size(model%steps))%model)
    type is(hist_gradient_boosting_regressor);print *,model%n_iter_
    type is(hist_gradient_boosting_classifier);print *,model%n_iter_
    end select
  end subroutine
  subroutine emit_search(search)
    class(grid_search_cv),intent(in)::search
    integer::candidate
    print *,size(search%cv_results_%params),search%best_index_
    print '( *(es25.16e3,1x))',search%cv_results_%split_test_score
    print '( *(es25.16e3,1x))',search%cv_results_%split_train_score
    print '( *(es25.16e3,1x))',search%cv_results_%mean_test_score
    print '( *(es25.16e3,1x))',search%cv_results_%std_test_score
    print '( *(es25.16e3,1x))',search%cv_results_%mean_train_score
    print '( *(es25.16e3,1x))',search%cv_results_%std_train_score
    print *,search%cv_results_%rank_test_score
    print '( *(es25.16e3,1x))',search%best_score_
    do candidate=1,size(search%cv_results_%params)
      value=search%cv_results_%params(candidate)%get(prefix//'learning_rate');call emit_parameter(value)
      value=search%cv_results_%params(candidate)%get(prefix//trim(axis_name));call emit_parameter(value)
    end do
    call emit_model(search%best_estimator_)
  end subroutine
  subroutine emit_parameter(value)
    type(parameter_value),intent(in)::value
    print *,value%kind
    select case(value%kind)
    case(1);print '( *(es25.16e3,1x))',value%real
    case(2);print *,value%integer
    case(3);print *,merge(1,0,value%logical)
    case(4);print '(a)',value%text
    case(5);print *
    end select
  end subroutine
  subroutine emit_model(model)
    class(*),intent(in)::model
    integer,allocatable::predicted(:)
    real(dp),allocatable::vector(:),matrix(:,:)
    if(kind==0)then
      vector=search_regression(model,q);print '( *(es25.16e3,1x))',vector
    else
      predicted=search_labels(model,q);print *,predicted
      matrix=search_probabilities(model,q);print '( *(es25.16e3,1x))',matrix
      matrix=search_decisions(model,q);print '( *(es25.16e3,1x))',matrix
    end if
    call emit_histogram(model)
  end subroutine
  recursive subroutine emit_histogram(model)
    class(*),intent(in)::model
    integer::stage,class
    real(dp),allocatable::curve(:,:)
    select type(model)
    type is(pipeline);call emit_histogram(model%steps(size(model%steps))%model)
    type is(hist_gradient_boosting_regressor)
      print *,model%n_iter_,model%n_features_in_,model%n_trees_per_iteration_,model%max_depth,model%max_leaf_nodes, &
        merge(1,0,model%do_early_stopping_)
      print '( *(es25.16e3,1x))',model%baseline_prediction_
      print '( *(es25.16e3,1x))',model%train_score_
      print '( *(es25.16e3,1x))',model%validation_score_
      print *,merge(1,0,model%is_categorical_)
      print *
      print *,[((size(model%predictors_(stage,class)%nodes_),stage=1,model%n_iter_),class=1,model%n_trees_per_iteration_)]
      if(weighted==0)then
        curve=model%compute_partial_dependence_recursion(reshape([0._dp,1._dp,2._dp],[3,1]),[1])
        print '( *(es25.16e3,1x))',curve
      else
        print *
      end if
    type is(hist_gradient_boosting_classifier)
      print *,model%n_iter_,model%n_features_in_,model%n_trees_per_iteration_,model%max_depth,model%max_leaf_nodes, &
        merge(1,0,model%do_early_stopping_)
      print '( *(es25.16e3,1x))',model%baseline_prediction_
      print '( *(es25.16e3,1x))',model%train_score_
      print '( *(es25.16e3,1x))',model%validation_score_
      print *,merge(1,0,model%is_categorical_)
      print *,model%classes_
      print *,[((size(model%predictors_(stage,class)%nodes_),stage=1,model%n_iter_),class=1,model%n_trees_per_iteration_)]
      if(weighted==0)then
        curve=model%compute_partial_dependence_recursion(reshape([0._dp,1._dp,2._dp],[3,1]),[1])
        print '( *(es25.16e3,1x))',curve
      else
        print *
      end if
    end select
  end subroutine
end program
