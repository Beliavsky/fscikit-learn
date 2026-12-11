program test_recursive_matrix
  use sklearn,only:dp,rfe,rfecv,ridge,linear_regression,logistic_regression,elastic_net,multi_task_elastic_net, &
    decision_tree_regressor,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,pipeline,standard_scaler, &
    grid_search_cv,param,parameter_set
  use sklearn_common,only:require
  use sklearn_metrics,only:mean_absolute_error,mean_squared_error
  use sklearn_search_adapters,only:reset_search_clone,set_search_params
  implicit none
  type(rfe)::model,copy,selector
  type(rfecv)::cv
  type(ridge)::reg
  type(linear_regression)::tail
  type(logistic_regression)::classifier
  type(elastic_net)::enet
  type(multi_task_elastic_net)::task
  type(decision_tree_regressor)::tree
  type(csr_matrix)::a,selected
  type(csc_matrix)::c
  type(pipeline)::chain,middle
  type(standard_scaler)::scale
  type(grid_search_cv)::search
  type(parameter_set)::params
  real(dp)::x(64,6),y(64,2),w(64),value
  real(dp),allocatable::prediction(:,:),saved(:,:),dense(:,:)
  integer::i,j,calls,public_calls
  character(32)::mode
  do i=1,64
    do j=1,6;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
  enddo
  y(:,1)=3*x(:,2)-1.2_dp*x(:,4);y(:,2)=2*x(:,5)+.4_dp*x(:,2)
  w=[(1+mod(i,7)*.2_dp,i=1,64)];a=csr_from_dense(x);c=csc_from_csr(a)
  reg%alpha=.0001_dp;reg%solver='lsqr';reg%tol=1.e-11_dp;reg%max_iter=1000
  model%n_features_to_select=3;cv%cv=3;cv%step=2
  allocate(model%estimator,source=reg);allocate(cv%estimator,source=reg)
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('unfitted');prediction=model%predict_matrix(x);error stop 'unfitted matrix accepted'
  case('length');call model%fit(x,y(:63,:));error stop 'target row mismatch accepted'
  case('empty_target');call model%fit(x,y(:,:0));error stop 'zero outputs accepted'
  case('classifier');call model%fit(x,y,classifier);error stop 'matrix classifier accepted'
  case('bad_weight');call model%fit(a,y,sample_weight=w(:63));error stop 'weight row mismatch accepted'
  case('cv_weight');call cv%fit(c,y,cv_sample_weight=w(:63));error stop 'CV weight mismatch accepted'
  case('scorer');cv%scoring='accuracy';call cv%fit(x,y);error stop 'classification scorer accepted'
  case('max_error');cv%scoring='neg_max_error';call cv%fit(a,y);error stop 'multioutput max_error accepted'
  case('bad_cv');cv%cv=1;call cv%fit(x,y);error stop 'invalid matrix CV accepted'
  case('mt_score_weight');call model%fit(x,y,task);value=model%score(x,y,w);error stop 'invalid multi-task score metadata accepted'
  case('mt_cv_score_weight');call cv%fit(x,y,task,cv_sample_weight=w);error stop 'invalid multi-task CV metadata accepted'
  end select
  selected=model%fit_transform(a,y,sample_weight=w)
  call require(all(model%get_support_indices()==[2,4,5]),'multiresponse squared coefficient importance')
  call require(selected%n_cols==3.and.model%n_outputs_==2.and.model%matrix_target_,'matrix target metadata')
  prediction=model%predict_matrix(x);saved=model%predict_matrix(c)
  call require(maxval(abs(prediction-saved))<1.e-11_dp,'dense and CSC matrix prediction')
  call require(model%score(a,y,w)>.999_dp,'weighted multiresponse R2')
  copy=model;call model%fit(x,y(:,:1));prediction=model%predict_matrix(a)
  call require(size(prediction,2)==1.and.model%n_outputs_==1.and.model%matrix_target_,'single-column target stays matrix')
  call model%fit(x,y(:,1));call require(.not.model%matrix_target_.and.model%n_outputs_==1,'vector refit clears matrix metadata')
  prediction=copy%predict_matrix(x);call require(maxval(abs(prediction-saved))<1.e-11_dp,'copied fitted matrix selector')
  cv%scoring='neg_mean_absolute_error';call cv%fit(c,y,sample_weight=w,cv_sample_weight=w)
  prediction=cv%predict_matrix(a)
  call require(abs(cv%score(x,y,w)+mean_absolute_error(y,prediction,sample_weight=w))<1.e-13_dp,'matrix named public scoring')
  calls=0;public_calls=0;cv%matrix_score_function=>score_matrix
  allocate(cv%cv_splits(2))
  cv%cv_splits(1)%train=[(i,i=48,1,-1),3,3];cv%cv_splits(1)%test=[(i,i=49,64)]
  cv%cv_splits(2)%train=[(i,i=1,64,2)];cv%cv_splits(2)%test=[(i,i=64,2,-2)]
  call cv%fit(a,y,sample_weight=w,cv_sample_weight=w)
  call require(calls==8,'matrix callback observes each base-model stage')
  call require(cv%score(c,y,w)<=0.and.public_calls==1,'matrix public callback receives RFECV and original columns')
  allocate(params%items(1));params%items(1)%name='scoring';params%items(1)%value=param('r2')
  call set_search_params(cv,params);call require(.not.associated(cv%matrix_score_function),'scoring replacement clears matrix callback')
  call reset_search_clone(cv);call require(.not.allocated(cv%estimator_).and.cv%n_outputs_==0.and..not.cv%matrix_target_, &
    'clone clears matrix learned metadata')
  call require(allocated(cv%cv_splits),'clone preserves explicit matrix CV plan')
  selector=copy;scale%with_mean=.false.
  allocate(chain%steps(2));chain%steps(1)%name='scale';chain%steps(2)%name='select'
  allocate(chain%steps(1)%model,source=scale);allocate(chain%steps(2)%model,source=selector)
  call chain%fit(a,y,w);call require(chain%score(x,y,w)>.999_dp,'matrix selector Pipeline tail')
  prediction=chain%predict_matrix(a);call require(size(prediction,2)==2,'Pipeline matrix response shape')
  allocate(middle%steps(2));middle%steps(1)%name='select';middle%steps(2)%name='reg'
  allocate(middle%steps(1)%model,source=selector);allocate(middle%steps(2)%model,source=tail)
  call middle%fit(a,y);call require(middle%score(x,y)>.999999_dp,'matrix selector intermediate Pipeline target')
  allocate(search%estimator,source=selector);search%cv=3;search%scoring='r2'
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
  search%param_grid(1)%axes(1)%name='n_features_to_select';search%param_grid(1)%axes(1)%values=[param(2),param(3)]
  search%param_grid(1)%axes(2)%name='estimator__alpha';search%param_grid(1)%axes(2)%values=[param(.0001_dp),param(.01_dp)]
  call search%fit(x,y);call require(search%score(x,y)>.999_dp,'matrix selector parameter search/refit')
  prediction=search%predict_matrix(x)
  call require(all(shape(prediction)==shape(y)).and.maxval(abs(prediction-y))<.01_dp,'regression selector search response dispatch')
  enet%alpha=.001_dp;enet%tol=1.e-11_dp;enet%warm_start=.true.
  call model%fit(a,y,enet);call require(model%score(x,y)>.999_dp,'matrix ElasticNet importance')
  task%alpha=.001_dp;task%tol=1.e-10_dp;task%warm_start=.true.
  call model%fit(x,y,task);call require(model%score(x,y)>.999_dp,'multi-task coefficient importance')
  tree%max_depth=5;tree%random_state=7
  call model%fit(c,y,tree);prediction=model%predict_matrix(x)
  call require(size(prediction,2)==2.and.model%score(x,y)>.8_dp,'multioutput tree feature importance')
  print *,'Recursive matrix targets: PASS'
contains
  real(dp)function score_matrix(base,y,x,stored,sample_weight)result(value)
    class(*),intent(in)::base
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::prediction(:,:)
    select type(base)
    class is(rfe)
      public_calls=public_calls+1
      if(present(stored))then
        call require(stored%n_cols==6,'matrix callback public columns');prediction=base%predict_matrix(stored)
      else
        call require(size(x,2)==6,'matrix callback public columns');prediction=base%predict_matrix(x)
      endif
    type is(ridge)
      calls=calls+1
      if(present(stored))then
        prediction=base%predict_matrix(stored)
      else
        prediction=base%predict_matrix(x)
      endif
    class default;error stop 'unexpected matrix scorer model'
    end select
    value=-mean_squared_error(y,prediction,sample_weight=sample_weight)
  end function
end program
