program test_target_csr
  use sklearn_common,only:dp,require
  use sklearn_compose,only:transformed_target_regressor
  use sklearn_linear_model,only:ridge,elastic_net
  use sklearn_neighbors,only:radius_neighbors_regressor
  use sklearn_dummy,only:dummy_regressor
  use sklearn_preprocessing,only:standard_scaler
  use sklearn_pipeline,only:pipeline
  use sklearn_function_transformer,only:function_transformer
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  implicit none
  type(transformed_target_regressor)::model,copy
  type(ridge)::regressor,direct
  type(elastic_net)::coordinate
  type(radius_neighbors_regressor)::radius
  type(dummy_regressor)::dummy
  type(standard_scaler)::scale,direct_scale
  type(function_transformer)::f
  type(pipeline)::workflow
  type(csr_matrix)::x,large,bad
  real(dp)::dense(8,3),y(8,2),weights(8)
  real(dp),allocatable::predicted(:,:),expected(:,:),transformed(:,:),vector(:),big_y(:,:)
  integer,allocatable::ptr(:),col(:)
  real(dp),allocatable::data(:)
  real(dp)::guard_score
  integer::i
  character(32)::mode
  call get_command_argument(1,mode)
  dense=reshape([0._dp,1._dp,2._dp,0._dp,3._dp,4._dp,0._dp,5._dp, &
    1._dp,0._dp,2._dp,3._dp,0._dp,1._dp,4._dp,2._dp, &
    0._dp,2._dp,0._dp,1._dp,3._dp,0._dp,2._dp,4._dp],[8,3])
  y(:,1)=2*dense(:,1)-dense(:,2)+1;y(:,2)=.3_dp*y(:,1)+dense(:,3)
  weights=[(real(i,dp),i=1,8)];x=csr_from_dense(dense)
  if(trim(mode)=='memory')then
    allocate(ptr(10001),col(10000),data(10000),big_y(10000,2))
    ptr=[(i,i=1,10001)];col=1000000000;data=1
    large=csr_from_arrays(10000,1000000000,ptr,col,data)
    big_y(:,1)=[(real(mod(i,7),dp),i=1,10000)];big_y(:,2)=2*big_y(:,1)+1
    allocate(model%regressor,source=dummy);allocate(model%transformer,source=scale)
    call model%fit(large,big_y);predicted=model%predict_matrix(large)
    call require(all(shape(predicted)==[10000,2]),'wide target CSR shape')
    call require(maxval(abs(predicted(:,1)-sum(big_y(:,1))/10000))<1.e-12_dp,'wide target CSR mean')
    print *,'target CSR memory PASS';stop
  end if
  if(trim(mode)=='unfitted')then
    predicted=model%predict_matrix(x);error stop 'missing unfitted guard'
  end if
  regressor%alpha=.2_dp;regressor%solver='lsqr';regressor%tol=1.e-10_dp
  allocate(model%regressor,source=regressor);allocate(model%transformer,source=scale)
  select case(trim(mode))
  case('invalid_csr')
    bad=x;bad%indices(1)=4;call model%fit(bad,y)
  case('empty')
    bad=csr_from_arrays(0,3,[1],[integer::],[real(dp)::]);call model%fit(bad,y(:0,:))
  case('samples')
    call model%fit(x,y(:7,:))
  case('weights')
    call model%fit(x,y,weights(:7))
  case('negative_weights')
    weights(1)=-1;call model%fit(x,y,weights)
    guard_score=model%score(x,y)
  case('transform_samples')
    deallocate(model%transformer);f%func=>remove_row;f%check_inverse=.false.
    allocate(model%transformer,source=f);model%check_inverse=.false.;call model%fit(x,y)
  end select
  if(len_trim(mode)>0.and.trim(mode)/='width'.and.trim(mode)/='vector')error stop 'guard did not run'
  call model%fit(x,y,weights)
  if(trim(mode)=='width')then
    bad=csr_from_dense(dense(:,:2));predicted=model%predict_matrix(bad);error stop 'missing width guard'
  end if
  if(trim(mode)=='vector')then
    vector=model%predict(x);error stop 'missing vector guard'
  end if
  call direct_scale%fit(y);transformed=direct_scale%transform(y);direct=regressor
  call direct%fit(x,transformed,weights);expected=direct_scale%inverse_transform(direct%predict_matrix(x))
  predicted=model%predict_matrix(x)
  call require(maxval(abs(predicted-expected))<1.e-11_dp,'joint CSR target direct reference')
  call require(maxval(abs(model%predict_matrix(dense)-predicted))<1.e-11_dp,'CSR fit dense query')
  copy=model;call model%fit(x,y(:,1));vector=model%predict(x)
  call require(copy%training_dim_==2.and.model%training_dim_==1,'owned target assignment and rank refit')
  call require(maxval(abs(copy%predict_matrix(x)-predicted))<1.e-12_dp,'target assignment retains fit')
  allocate(workflow%steps(2));workflow%steps(1)%name='encode';workflow%steps(2)%name='target'
  f=function_transformer();f%func_dense_to_csr=>sparsify;f%func_csr=>sparse_identity;f%check_inverse=.false.
  allocate(workflow%steps(1)%model,source=f);allocate(workflow%steps(2)%model,source=copy)
  call workflow%fit(dense,y,weights)
  call require(maxval(abs(workflow%predict_matrix(x)-predicted))<1.e-11_dp,'CSR target pipeline matrix response')
  call require(abs(workflow%score(x,y,weights)-copy%score(x,y,weights))<1.e-12_dp,'CSR target pipeline matrix score')
  call workflow%fit(x,y(:,1),weights)
  call copy%fit(x,y(:,1),weights)
  call require(maxval(abs(workflow%predict(x)-copy%predict(x)))<1.e-11_dp,'CSR target pipeline scalar response')
  call direct%fit(x,y(:,1),weights)
  call require(abs(copy%score(x,y(:,1),weights)-direct%score(x,y(:,1),weights))<1.e-10_dp,'CSR vector wrapper score')
  deallocate(copy%regressor);coordinate%alpha=.03_dp;coordinate%l1_ratio=.4_dp;coordinate%tol=1.e-10_dp
  allocate(copy%regressor,source=coordinate);call copy%fit(dense,y,weights)
  call coordinate%fit(dense,transformed,weights);expected=direct_scale%inverse_transform(coordinate%predict_matrix(x))
  call require(maxval(abs(copy%predict_matrix(x)-expected))<1.e-10_dp,'weighted dense coordinate wrapper and CSR query')
  deallocate(copy%regressor);radius%radius=100;radius%weights='distance';allocate(copy%regressor,source=radius)
  call copy%fit(dense,y);call radius%fit(dense,transformed)
  expected=direct_scale%inverse_transform(radius%predict_matrix(x))
  call require(maxval(abs(copy%predict_matrix(x)-expected))<1.e-11_dp,'dense joint radius wrapper and CSR query')
  call copy%fit(x,y)
  call require(maxval(abs(copy%predict_matrix(dense)-expected))<1.e-11_dp,'CSR joint radius wrapper and dense query')
  print *,'target CSR lifecycle PASS'
contains
  function sparsify(a)result(b)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::b
    b=csr_from_dense(a)
  end function
  function sparse_identity(a)result(b)
    type(csr_matrix),intent(in)::a
    type(csr_matrix)::b
    b=a
  end function
  function remove_row(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    b=a(:size(a,1)-1,:)
  end function
end program
