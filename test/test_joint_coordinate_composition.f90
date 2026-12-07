program test_joint_coordinate_composition
  use sklearn_common,only:dp,require
  use sklearn_linear_model,only:elastic_net,lasso
  use sklearn_pipeline,only:pipeline
  use sklearn_compose,only:transformed_target_regressor
  use sklearn_preprocessing,only:standard_scaler
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_matrix_regression,only:matrix_regressor_supported
  use sklearn_validation,only:cross_validate,cross_val_predict,cross_validation_options,cross_validation_result,matrix_cv_prediction
  use sklearn_metrics,only:mean_squared_error
  implicit none
  type(pipeline)::model,copy
  type(transformed_target_regressor)::wrapper
  type(elastic_net)::base,direct,cold
  type(lasso)::lasso_base,lasso_direct
  type(standard_scaler)::scale
  type(csr_matrix)::x,large
  type(cross_validation_options)::options
  type(cross_validation_result)::cv
  type(matrix_cv_prediction)::out_of_fold
  real(dp)::dense(20,4),y(20,2),weights(20)
  real(dp),allocatable::expected(:,:),prediction(:,:),z(:,:),big_y(:,:),data(:)
  integer,allocatable::ptr(:),col(:)
  integer::i,fit
  character(32)::mode
  call get_command_argument(1,mode)
  if(trim(mode)=='memory')then
    allocate(ptr(1001),col(2000),data(2000),big_y(1000,2));ptr=[(2*i+1,i=0,1000)]
    do i=1,1000
      col(2*i-1:2*i)=[1,100000];data(2*i-1:2*i)=[real(mod(i,7),dp),real(mod(i,5),dp)]
      big_y(i,:)=[2*data(2*i-1)-data(2*i),data(2*i-1)+data(2*i)]
    end do
    large=csr_from_arrays(1000,100000,ptr,col,data);base%max_iter=1;base%alpha=.1_dp
    allocate(model%steps(1));model%steps(1)%name='coordinate';allocate(model%steps(1)%model,source=base)
    call model%fit(large,big_y);prediction=model%predict_matrix(large)
    call require(all(shape(prediction)==[1000,2]),'wide joint coordinate prediction shape')
    select type(fitted=>model%steps(1)%model)
    type is(elastic_net)
      call require(all(shape(fitted%coef_matrix_)==[2,100000]),'wide joint coordinate coefficients')
    end select
    print *,'joint coordinate memory PASS';stop
  end if
  do i=1,20
    dense(i,:)=[sin(real(i,dp)),cos(.3_dp*i),real(mod(i,7),dp)/7,cos(.7_dp*i)]
  end do
  y(:,1)=2*dense(:,1)-dense(:,2)+.7_dp*dense(:,3);y(:,2)=-dense(:,1)+3*dense(:,2)+2
  weights=1;weights(:3)=0;x=csr_from_dense(dense)
  base%alpha=.03_dp;base%l1_ratio=.4_dp;base%tol=1.e-14_dp;base%max_iter=2;base%warm_start=.true.
  direct=base;cold=base
  call require(matrix_regressor_supported(base),'joint coordinate capability registry')
  allocate(model%steps(1));model%steps(1)%name='coordinate';allocate(model%steps(1)%model,source=base)
  do fit=1,2
    call model%fit(dense,y,weights);call direct%fit(dense,y,weights)
    expected=direct%predict_matrix(x);prediction=model%predict_matrix(x)
    call require(maxval(abs(prediction-expected))<1.e-13_dp,'dense joint coordinate weighted warm refit')
    call require(abs(model%score(x,y,weights)-direct%score(x,y,weights))<1.e-13_dp,'joint coordinate matrix score')
  end do
  copy=model;call model%fit(x,y,weights);call direct%fit(x,y,weights)
  call require(maxval(abs(model%predict_matrix(dense)-direct%predict_matrix(dense)))<1.e-13_dp,'CSR joint coordinate warm refit and dense query')
  call require(maxval(abs(copy%predict_matrix(x)-prediction))<1.e-13_dp,'owned coordinate Pipeline assignment')
  call scale%fit(y);z=scale%transform(y)
  call base%fit(x,2*y+1,weights)
  allocate(wrapper%regressor,source=base);allocate(wrapper%transformer,source=scale)
  call wrapper%fit(dense,y,weights);call cold%fit(dense,z,weights)
  expected=scale%inverse_transform(cold%predict_matrix(x))
  call require(maxval(abs(wrapper%predict_matrix(x)-expected))<1.e-12_dp,'target coordinate clone drops prior fitted warm coefficients')
  select type(fitted=>wrapper%regressor_)
  type is(elastic_net)
    call require(fitted%n_targets_==2.and.fitted%matrix_target_,'one joint coordinate target estimator')
  class default
    error stop 'joint coordinate wrapper must retain one estimator'
  end select
  lasso_base%alpha=.03_dp;lasso_base%tol=1.e-10_dp;lasso_direct=lasso_base
  deallocate(wrapper%regressor);allocate(wrapper%regressor,source=lasso_base)
  call wrapper%fit(x,y,weights);call lasso_direct%fit(x,z,weights)
  expected=scale%inverse_transform(lasso_direct%predict_matrix(dense))
  call require(maxval(abs(wrapper%predict_matrix(dense)-expected))<1.e-12_dp,'joint CSR Lasso target fit')
  options%cv=3;options%return_indices=.true.;options%return_estimator=.true.
  options%scoring='neg_mean_squared_error'
  cv=cross_validate(base,dense,y,options,weights)
  do i=1,3
    direct=elastic_net()
    direct%alpha=base%alpha;direct%l1_ratio=base%l1_ratio;direct%tol=base%tol
    direct%max_iter=base%max_iter;direct%warm_start=base%warm_start
    call direct%fit(dense(cv%indices(i)%train,:),y(cv%indices(i)%train,:),weights(cv%indices(i)%train))
    prediction=direct%predict_matrix(dense(cv%indices(i)%test,:))
    call require(abs(cv%test_score(i,1)+mean_squared_error(y(cv%indices(i)%test,:),prediction))<1.e-12_dp,'coordinate CV cold constructor clones and sliced weights')
  end do
  out_of_fold=cross_val_predict(base,dense,y,options,weights)
  call require(all(shape(out_of_fold%values)==shape(y)),'joint coordinate out-of-fold response')
  options%scoring='auto';cv=cross_validate(base,dense,y,options,weights)
  call require(all(shape(cv%test_score)==[3,1]),'coordinate automatic CV score registration')
  print *,'joint coordinate composition PASS'
end program
