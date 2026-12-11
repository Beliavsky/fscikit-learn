program test_recursive_cv
  use sklearn,only:dp,rfecv,ridge,logistic_regression,ridge_classifier,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,param,parameter_set, &
    pipeline,grid_search_cv
  use sklearn_common,only:require
  use sklearn_metrics,only:mean_absolute_error,mean_squared_error,roc_auc_score,average_precision_score
  use sklearn_search_adapters,only:set_search_params,reset_search_clone
  implicit none
  type(rfecv)::model,copy,classification,constant_model
  type(ridge)::base
  type(logistic_regression)::lr
  type(ridge_classifier)::linear_class
  type(csr_matrix)::a
  type(csc_matrix)::b
  type(parameter_set)::params
  type(pipeline)::pipe
  type(grid_search_cv)::direct,nested
  real(dp)::x(36,6),y(36),weights(36)
  real(dp),allocatable::prediction(:),response(:,:)
  integer::i,j,multilabels(36),labels(36),fold_calls=0,public_calls=0
  character(32)::mode
  do i=1,36
    do j=1,6;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
  enddo
  y=2*x(:,2)-1.7*x(:,4)+.2_dp*sin([(i*.3_dp,i=1,36)])
  weights=[(1+mod(i,7)*.2_dp,i=1,36)];labels=merge(1,-1,y>0)
  a=csr_from_dense(x);b=csc_from_csr(a)
  base%alpha=.1_dp;base%solver='lsqr';base%tol=1.e-11_dp;base%max_iter=1000
  lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500
  allocate(model%estimator,source=base);model%step=2;model%cv=1
  allocate(model%cv_splits(2))
  model%cv_splits(1)%train=[(i,i=24,1,-1),3,3];model%cv_splits(1)%test=[36,34,32,30,28,26,24,24]
  model%cv_splits(2)%train=[(i,i=1,36,2)];model%cv_splits(2)%test=[(i,i=36,2,-2)]
  model%scoring='neg_mean_absolute_error'
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('unknown');model%scoring='missing_score'
  case('regressor_class_score');model%scoring='accuracy'
  case('empty_plan');deallocate(model%cv_splits);allocate(model%cv_splits(0))
  case('unallocated');deallocate(model%cv_splits(1)%train)
  case('train_bounds');model%cv_splits(1)%train(1)=37
  case('test_bounds');model%cv_splits(1)%test(1)=0
  case('empty_train');model%cv_splits(1)%train=[integer::]
  case('bad_cv');deallocate(model%cv_splits)
  case('no_proba')
    deallocate(model%estimator);allocate(model%estimator,source=linear_class);model%scoring='neg_log_loss'
    call model%fit(a,labels);error stop 'missing probabilities accepted'
  end select
  call model%fit(x,y,sample_weight=weights,cv_sample_weight=weights(36:1:-1))
  call require(len_trim(mode)==0,'invalid CV/scorer configuration accepted')
  prediction=model%predict(x)
  call require(abs(model%score(x,y,weights)+mean_absolute_error(y,prediction,sample_weight=weights))<1.e-12_dp,'configured public RFECV score')
  call require(size(model%cv_results_%split_test_score,2)==2.and.model%cv==1,'explicit plans override integer CV')
  copy=model;call copy%fit(b,y,sample_weight=weights,cv_sample_weight=weights(36:1:-1))
  call require(all(copy%ranking_==model%ranking_),'CSC custom plan selection')
  call require(maxval(abs(copy%cv_results_%split_test_score-model%cv_results_%split_test_score))<1.e-12_dp,'weighted reordered/duplicate split scores')
  model%score_function=>callback
  call model%fit(a,y,sample_weight=weights,cv_sample_weight=weights)
  prediction=model%predict(x)
  call require(abs(model%score(x,y,weights)+mean_absolute_error(y,prediction,sample_weight=weights)+.006_dp)<1.e-12_dp,'callback public selector/original columns')
  call require(fold_calls==8.and.public_calls==1,'callback receives fitted bases during folds and selector during public score')
  allocate(classification%estimator,source=lr);classification%cv=3;classification%step=2;classification%scoring='roc_auc'
  call classification%fit(a,labels);response=classification%decision_function(x)
  call require(abs(classification%score(b,labels,weights)-roc_auc_score(labels,response(:,1),sample_weight=weights))<1.e-12_dp,'response-based classifier score')
  multilabels=[(mod(i,3),i=1,36)];classification%scoring='average_precision'
  call classification%fit(a,multilabels);response=classification%decision_function(x)
  call require(abs(classification%score(x,multilabels)-average_precision_score(multilabels,response))<1.e-12_dp,'multiclass AP retains fixed positive label 1')
  classification%scoring='neg_log_loss'
  allocate(direct%estimator,source=classification);direct%cv=3;direct%scoring='auto'
  allocate(direct%param_grid(1));allocate(direct%param_grid(1)%axes(1))
  direct%param_grid(1)%axes(1)%name='estimator__C';direct%param_grid(1)%axes(1)%values=[param(.5_dp),param(1._dp)]
  call direct%fit(x,labels)
  call require(direct%score(x,labels)<0,'classifier search delegates configured RFECV score')
  allocate(pipe%steps(1));pipe%steps(1)%name='select';allocate(pipe%steps(1)%model,source=classification)
  allocate(nested%estimator,source=pipe);nested%cv=3;nested%scoring='auto'
  allocate(nested%param_grid(1));allocate(nested%param_grid(1)%axes(1))
  nested%param_grid(1)%axes(1)%name='select__estimator__C';nested%param_grid(1)%axes(1)%values=[param(.5_dp),param(1._dp)]
  call nested%fit(x,labels)
  call require(nested%score(x,labels)<0,'Pipeline classifier search delegates configured RFECV score')
  constant_model=copy;constant_model%cv_splits=copy%cv_splits(:1);constant_model%cv_splits(1)%test=[integer::]
  constant_model%score_function=>constant_score
  call constant_model%fit(a,y)
  call require(constant_model%n_features_==1.and.all(constant_model%cv_results_%mean_test_score==42), 'single/empty test split callback')
  call require(all(constant_model%cv_results_%std_test_score==0),'one-fold standard deviation')
  call reset_search_clone(model)
  call require(allocated(model%cv_splits).and.associated(model%score_function).and..not.allocated(model%support_),'clone preserves scorer and fold controls')
  allocate(params%items(2));params%items(1)%name='scoring';params%items(1)%value=param('neg_mean_squared_error')
  params%items(2)%name='cv';params%items(2)%value=param(4)
  call set_search_params(model,params)
  call require(model%scoring=='neg_mean_squared_error'.and..not.associated(model%score_function),'search scorer replacement')
  call require(model%cv==4.and..not.allocated(model%cv_splits),'search CV replacement clears explicit plan')
  print *,'Recursive CV controls: PASS'
contains
  real(dp)function callback(estimator,x,stored,yr,yi,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::p(:)
    integer::width
    if(present(stored))then
      width=stored%n_cols
    else
      width=size(x,2)
    endif
    select type(estimator)
    class is(rfecv)
      public_calls=public_calls+1
      if(present(stored))then
        p=estimator%predict(stored)
      else
        p=estimator%predict(x)
      endif
    type is(ridge)
      fold_calls=fold_calls+1
      if(present(stored))then
        p=estimator%predict(stored)
      else
        p=estimator%predict(x)
      endif
    class default;error stop 'unexpected callback model type'
    end select
    value=-mean_absolute_error(yr,p,sample_weight=sample_weight)-.001_dp*width
  end function
  real(dp)function constant_score(estimator,x,stored,yr,yi,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    type(csr_matrix),optional,intent(in)::stored
    value=42
  end function
end program
