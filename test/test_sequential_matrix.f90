program test_sequential_matrix
  use sklearn,only:dp,sequential_feature_selector,ridge,decision_tree_classifier,csr_matrix,csr_from_dense, &
    csc_matrix,csc_from_csr,kfold,pipeline
  use sklearn_common,only:require
  use sklearn_matrix_regression,only:predict_matrix_regressor
  use sklearn_metrics,only:mean_squared_error
  use sklearn_feature_storage,only:composition_matrix
  implicit none
  type(sequential_feature_selector)::model,explicit,copy
  type(ridge)::base
  type(decision_tree_classifier)::tree
  type(csr_matrix)::a,zs
  type(csc_matrix)::c
  type(kfold)::splitter
  type(pipeline)::chain
  type(composition_matrix)::mixed
  real(dp)::x(48,5),y(48,2),value
  real(dp),allocatable::z(:,:),bad(:,:)
  integer::i,j,labels(48,2),calls
  logical,allocatable::mask(:)
  character(32)::mode
  do i=1,48
    do j=1,5;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
  enddo
  y(:,1)=3*x(:,2)-x(:,4);y(:,2)=-x(:,2)+4*x(:,4)
  labels=merge(1,0,y>0);a=csr_from_dense(x);c=csc_from_csr(a)
  base%alpha=.01_dp;base%solver='lsqr';base%tol=1.e-12_dp
  model%n_features_to_select=2;model%cv=3;allocate(model%estimator,source=base)
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('shape');call model%fit(x,y(:47,:));error stop 'bad rows accepted'
  case('empty_outputs');call model%fit(x,y(:,:0));error stop 'empty outputs accepted'
  case('fractional');bad=real(labels,dp);bad(1,1)=.5_dp;call model%fit(x,bad,tree);error stop 'fractional labels accepted'
  case('scorer');model%scoring='unknown';call model%fit(x,y);error stop 'unknown scorer accepted'
  end select
  z=model%fit_transform(x,y);mask=model%get_support()
  call require(all(model%get_support_indices()==[2,4]),'joint regression informative features')
  call require(all(z==x(:,[2,4])),'dense matrix fit_transform')
  copy=model;zs=model%fit_transform(a,y);call require(all(model%support_.eqv.mask),'CSR matrix regression')
  zs=model%fit_transform(c,y);call require(all(zs%to_dense()==z),'CSC matrix fit_transform')
  call require(.not.allocated(base%coef_),'caller estimator remains unfitted')
  model%direction='backward';call model%fit(x,y);call require(all(model%support_.eqv.mask),'backward joint regression')
  model=copy;model%matrix_score_function=>custom;model%scoring='custom';calls=0
  call model%fit(a,y);call require(calls==27,'matrix callback called per candidate fold')
  call require(all(model%support_.eqv.mask),'custom matrix scorer')
  nullify(model%matrix_score_function);model%scoring='auto'
  tree%max_depth=3;tree%random_state=7;call model%fit(x,labels,tree)
  explicit=model;splitter%n_splits=3;explicit%cv_splits=splitter%split(48);call explicit%fit(a,labels,tree)
  call require(all(model%support_.eqv.explicit%support_),'multilabel classifier defaults to KFold')
  call model%fit(c,labels,tree);call require(all(model%support_.eqv.explicit%support_),'integer matrix CSC overload')
  allocate(chain%steps(1));chain%steps(1)%name='select';allocate(chain%steps(1)%model,source=copy)
  mixed=chain%fit_transform_mixed(x,y);z=mixed%dense
  call require(all(z==x(:,[2,4])),'Pipeline dense matrix selector')
  mixed=chain%fit_transform_mixed(a,y);zs=mixed%sparse
  call require(all(zs%to_dense()==z),'Pipeline CSR matrix selector')
  print *,'Sequential matrix targets: PASS'
contains
  real(dp)function custom(estimator,y,x,stored,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::prediction(:,:)
    calls=calls+1
    if(present(stored))then
      prediction=predict_matrix_regressor(estimator,stored)
    else
      prediction=predict_matrix_regressor(estimator,x)
    endif
    value=-mean_squared_error(y,prediction)
  end function
end program
