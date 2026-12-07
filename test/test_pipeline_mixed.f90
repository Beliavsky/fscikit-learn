program test_pipeline_mixed
  use sklearn_common,only:dp,require
  use sklearn_pipeline,only:pipeline
  use sklearn_feature_composition,only:feature_union,column_transformer,composition_matrix
  use sklearn_function_transformer,only:function_transformer
  use sklearn_preprocessing,only:standard_scaler
  use sklearn_linear_model,only:ridge,logistic_regression
  use sklearn_naive_bayes,only:gaussian_nb
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  implicit none
  type(pipeline)::model,transformer,copy
  type(function_transformer)::encode,identity
  type(standard_scaler)::scale,direct_scale
  type(ridge)::regressor,direct
  type(logistic_regression)::classifier
  type(gaussian_nb)::unsupported
  type(composition_matrix)::features,restored,query
  type(feature_union)::joined
  type(column_transformer)::columns
  type(csr_matrix)::sparse,scaled,large
  real(dp)::x(8,3),y(8),weight(8)
  real(dp),allocatable::prediction(:),expected(:),matrix(:,:),probability(:,:)
  integer::i
  integer,allocatable::target(:),labels(:),ptr(:),col(:)
  real(dp),allocatable::values(:)
  character(32)::mode
  call get_command_argument(1,mode)
  x=reshape([0._dp,1._dp,2._dp,0._dp,3._dp,4._dp,0._dp,5._dp, &
    1._dp,0._dp,2._dp,3._dp,0._dp,1._dp,4._dp,2._dp, &
    0._dp,2._dp,0._dp,1._dp,3._dp,0._dp,2._dp,4._dp],[8,3])
  y=2*x(:,1)-x(:,2)+.5_dp*x(:,3)+1;weight=[(real(i,dp),i=1,8)]
  sparse=csr_from_dense(x)
  if(trim(mode)=='unfitted')then
    allocate(model%steps(1));model%steps(1)%name='pass';model%steps(1)%action='passthrough'
    query=model%transform_mixed(sparse);error stop 'unfitted guard did not run'
  end if
  if(trim(mode)=='unsupported')then
    allocate(model%steps(1));model%steps(1)%name='dense_only';allocate(model%steps(1)%model,source=unsupported)
    target=merge(3,8,y>4);call model%fit(sparse,target);error stop 'unsupported guard did not run'
  end if
  if(trim(mode)=='intermediate')then
    allocate(model%steps(2));model%steps(1)%name='regression';allocate(model%steps(1)%model,source=regressor)
    model%steps(2)%name='pass';model%steps(2)%action='passthrough'
    call model%fit(sparse,y);error stop 'intermediate guard did not run'
  end if
  if(trim(mode)=='memory')then
    allocate(ptr(10001),col(10000),values(10000));ptr=[(i,i=1,10001)];col=1000000000;values=1
    large=csr_from_arrays(10000,1000000000,ptr,col,values)
    allocate(model%steps(2));model%steps(1)%name='identity';model%steps(2)%name='pass'
    allocate(model%steps(1)%model,source=identity);model%steps(2)%action='passthrough'
    features=model%fit_transform_mixed(large);query=model%transform_mixed(large)
    call require(features%is_sparse().and.query%sparse%nnz()==10000,'sparse pipeline wide result')
    call require(features%n_cols()==1000000000.and.all(query%sparse%data==1),'sparse pipeline wide values')
    print *,'mixed pipeline memory PASS';stop
  end if
  encode%func_dense_to_csr=>double_dense;encode%func_csr=>double_sparse
  encode%inverse_func=>half_dense;encode%inverse_func_csr_to_dense=>half_sparse
  encode%check_inverse=.false.;encode%feature_names_out='one-to-one';scale%with_mean=.false.
  allocate(transformer%steps(2));transformer%steps(1)%name='encode';transformer%steps(2)%name='scale'
  allocate(transformer%steps(1)%model,source=encode);allocate(transformer%steps(2)%model,source=scale)
  if(trim(mode)=='legacy_fit')then
    matrix=transformer%fit_transform(x);error stop 'legacy fit guard did not run'
  end if
  if(trim(mode)=='legacy_query')then
    call transformer%fit(x);matrix=transformer%transform(x);error stop 'legacy query guard did not run'
  end if
  features=transformer%fit_transform_mixed(x);restored=transformer%inverse_transform_mixed(features%sparse)
  call require(features%is_sparse().and..not.restored%is_sparse(),'mixed forward/inverse storage')
  call require(maxval(abs(restored%dense-x))<1.e-12_dp,'mixed inverse values')
  copy=transformer;query=copy%transform_mixed(sparse)
  call require(maxval(abs(query%to_dense()-features%to_dense()))<1.e-12_dp,'owned pipeline assignment and CSR query')
  allocate(joined%transformer_list(2));joined%transformer_list(1)%name='pipeline';joined%transformer_list(2)%name='raw'
  allocate(joined%transformer_list(1)%model,source=transformer);joined%transformer_list(2)%action='passthrough'
  query=joined%fit_transform_mixed(x);call require(query%is_sparse().and.query%n_cols()==6,'pipeline inside feature union')
  allocate(columns%transformers(1));columns%transformers(1)%name='pipeline';columns%transformers(1)%columns=[1,3]
  allocate(columns%transformers(1)%model,source=transformer);columns%sparse_threshold=1
  query=columns%fit_transform_mixed(sparse);call require(query%n_cols()==2,'pipeline inside CSR columns')
  regressor%alpha=.2_dp;regressor%solver='lsqr';direct=regressor
  allocate(model%steps(3));model%steps(:2)=transformer%steps
  model%steps(3)%name='regression';allocate(model%steps(3)%model,source=regressor)
  call model%fit(x,y,weight);prediction=model%predict(sparse)
  scaled=double_sparse(sparse);direct_scale%with_mean=.false.;call direct_scale%fit(scaled)
  scaled=direct_scale%transform(scaled);call direct%fit(scaled,y,weight);expected=direct%predict(scaled)
  call require(maxval(abs(prediction-expected))<1.e-10_dp,'CSR regression tail')
  call require(abs(model%score(sparse,y,weight)-direct%score(scaled,y,weight))<1.e-12_dp,'CSR regression scoring')
  classifier%solver='lbfgs'
  deallocate(model%steps(3)%model);allocate(model%steps(3)%model,source=classifier)
  target=merge(3,8,y>4);call model%fit(sparse,target,weight)
  labels=model%predict_class(x);probability=model%predict_proba(sparse)
  call require(size(labels)==8.and.all(shape(probability)==[8,2]),'CSR classifier responses')
  call require(maxval(abs(sum(probability,dim=2)-1))<1.e-12_dp,'CSR probabilities normalized')
  print *,'mixed pipeline lifecycle PASS'
contains
  function double_dense(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(2*input)
  end function
  function double_sparse(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    output=input;output%data=2*input%data
  end function
  function half_dense(input)result(output)
    real(dp),intent(in)::input(:,:)
    real(dp),allocatable::output(:,:)
    output=input/2
  end function
  function half_sparse(input)result(output)
    type(csr_matrix),intent(in)::input
    real(dp),allocatable::output(:,:)
    output=input%to_dense()/2
  end function
end program
