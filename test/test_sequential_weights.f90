program test_sequential_weights
  use sklearn,only:dp,sequential_feature_selector,ridge,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,kfold,pipeline
  use sklearn_common,only:require
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_recursive_bases,only:recursive_regression
  use sklearn_matrix_regression,only:predict_matrix_regressor
  use sklearn_metrics,only:mean_squared_error
  implicit none
  type(sequential_feature_selector)::model,copy
  type(ridge)::base
  type(csr_matrix)::a,zs
  type(csc_matrix)::c
  type(kfold)::splitter
  type(pipeline)::chain
  type(composition_matrix)::mixed
  real(dp)::x(48,5),targets(48,2),w(48),v(48)
  real(dp),allocatable::z(:,:)
  integer::i,j,calls
  character(32)::mode
  do i=1,48
    do j=1,5;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
  enddo
  targets(:,1)=3*x(:,2)-x(:,4);targets(:,2)=-x(:,2)+4*x(:,4)
  w=[(.1_dp+mod(i,7)*.4_dp,i=1,48)];v=[(.2_dp+i*.03_dp,i=1,48)]
  a=csr_from_dense(x);c=csc_from_csr(a);base%alpha=.01_dp;base%solver='lsqr';base%tol=1.e-12_dp
  model%n_features_to_select=2;allocate(model%estimator,source=base)
  splitter%n_splits=3;model%cv_splits=splitter%split(48);model%cv_splits=model%cv_splits([3,1,3,2])
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('fit_length');call model%fit(x,targets(:,1),sample_weight=w(:47));error stop 'bad fit weights accepted'
  case('score_length');call model%fit(a,targets,cv_sample_weight=v(:47));error stop 'bad score weights accepted'
  case('legacy_callback');model%score_function=>legacy;call model%fit(x,targets(:,1),cv_sample_weight=v);error stop 'weightless callback accepted weights'
  case('dual_callback');model%score_function=>legacy;model%weighted_score_function=>weighted;call model%fit(x,targets(:,1));error stop 'two vector callbacks accepted'
  case('pipeline_transform')
    allocate(chain%steps(1));chain%steps(1)%name='select';allocate(chain%steps(1)%model,source=model)
    mixed=chain%fit_transform_mixed(x,targets,sample_weight=w);error stop 'Pipeline SFS weighted fit_transform accepted'
  end select
  model%scoring='neg_mean_squared_error';copy=model
  z=model%fit_transform(x,targets(:,1),sample_weight=w,cv_sample_weight=v)
  call require(all(model%get_support_indices()==[2,4]),'weighted vector regression selection')
  zs=model%fit_transform(c,targets,sample_weight=w,cv_sample_weight=v)
  call require(all(zs%to_dense()==z),'weighted matrix CSC fit_transform')
  model%weighted_score_function=>weighted;calls=0
  call model%fit(a,targets(:,1),sample_weight=w,cv_sample_weight=v)
  call require(calls==36,'weighted vector callback candidate/fold count')
  nullify(model%weighted_score_function);model%matrix_score_function=>matrix_weighted;calls=0
  call model%fit(x,targets,sample_weight=w,cv_sample_weight=v)
  call require(calls==36,'weighted matrix callback candidate/fold count')
  call require(.not.allocated(base%coef_),'caller estimator ownership with weights')
  allocate(chain%steps(1));chain%steps(1)%name='select';allocate(chain%steps(1)%model,source=copy)
  call chain%fit(x,targets,sample_weight=w);mixed=chain%transform_mixed(x)
  call require(all(mixed%dense==z),'weighted Pipeline dense matrix transform')
  call chain%fit(a,targets(:,1),sample_weight=w);mixed=chain%transform_mixed(a)
  call require(all(mixed%sparse%to_dense()==z),'weighted Pipeline sparse vector transform')
  call chain%fit(a,targets,sample_weight=w)
  print *,'Sequential selection weights: PASS'
contains
  subroutine check_weights(y,weights)
    real(dp),intent(in)::y(:),weights(:)
    integer::row,index(1)
    do row=1,size(y)
      index=minloc(abs(targets(:,1)-y(row)))
      call require(abs(weights(row)-v(index(1)))<1.e-15_dp,'test-row score weights preserve fold order')
    enddo
  end subroutine
  real(dp)function weighted(estimator,x,stored,yr,yi,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    integer,optional,intent(in)::yi(:)
    calls=calls+1;call require(present(sample_weight),'vector callback receives scoring weights')
    call check_weights(yr,sample_weight)
    value=-mean_squared_error(yr,recursive_regression(estimator,x,stored),sample_weight=sample_weight)
  end function
  real(dp)function matrix_weighted(estimator,y,x,stored,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::prediction(:,:)
    calls=calls+1;call require(present(sample_weight),'matrix callback receives scoring weights')
    call check_weights(y(:,1),sample_weight)
    if(present(stored))then
      prediction=predict_matrix_regressor(estimator,stored)
    else
      prediction=predict_matrix_regressor(estimator,x)
    endif
    value=-mean_squared_error(y,prediction,sample_weight=sample_weight)
  end function
  real(dp)function legacy(estimator,x,stored,yr,yi)result(value)
    class(*),intent(in)::estimator
    real(dp),optional,intent(in)::x(:,:),yr(:)
    type(csr_matrix),optional,intent(in)::stored
    integer,optional,intent(in)::yi(:)
    value=0
  end function
end program
