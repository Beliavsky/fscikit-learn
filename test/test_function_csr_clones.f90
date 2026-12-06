program test_function_csr_clones
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_function_transformer,only:function_transformer
  use sklearn_feature_composition,only:column_transformer
  use sklearn_compose,only:transformed_target_regressor
  implicit none
  type(function_transformer)::prototype
  type(column_transformer)::columns
  type(transformed_target_regressor)::target
  type(csr_matrix)::sparse
  real(dp)::x(6,2),y(6)
  real(dp),allocatable::z(:,:)
  integer::i
  do i=1,6;x(i,:)=[real(i,dp),real(i*i,dp)];end do
  y=3*x(:,1)+1;sparse=csr_from_dense(x)
  prototype%func_csr=>scale;prototype%inverse_func_csr=>undo
  prototype%validate=.true.;prototype%accept_sparse=.true.;prototype%feature_names_out='one-to-one'
  call prototype%fit(sparse)
  allocate(columns%transformers(1));columns%transformers(1)%name='identity'
  columns%transformers(1)%columns=[1];allocate(columns%transformers(1)%model,source=prototype)
  z=columns%fit_transform(x)
  call require(all(z(:,1)==x(:,1)),'Dense composition keeps independent dense callback route')
  select type(child=>columns%transformers_(1)%model)
  type is(function_transformer)
    call require(child%accept_sparse.and.associated(child%func_csr).and.associated(child%inverse_func_csr), &
      'Column transformer constructor clone preserves sparse configuration')
    call require(child%n_features_in_==1.and..not.child%inverse_checked_,'Column clone resets prior sparse fit metadata')
  class default;error stop 'wrong column clone type'
  end select
  allocate(target%transformer,source=prototype);call target%fit(x,y)
  select type(child=>target%transformer_)
  type is(function_transformer)
    call require(child%accept_sparse.and.associated(child%func_csr).and.associated(child%inverse_func_csr), &
      'Target transformer constructor clone preserves sparse configuration')
    call require(child%n_features_in_==1.and..not.child%inverse_checked_,'Target clone resets prior sparse fit metadata')
  class default;error stop 'wrong target clone type'
  end select
  call require(prototype%n_features_in_==2.and.prototype%inverse_checked_,'Constructor cloning preserves prototype fit state')
  call require(maxval(abs(target%predict(x)-y))<1.e-10_dp,'Target clone dense behavior remains correct')
  print *, 'CSR FunctionTransformer constructor clones: PASS'
contains
  function scale(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    output=input;output%data=2*input%data
  end function
  function undo(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    output=input;output%data=input%data/2
  end function
end program
