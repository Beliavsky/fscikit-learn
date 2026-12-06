program test_function_mixed
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_function_transformer,only:function_transformer
  implicit none
  type(function_transformer)::model,copy
  type(csr_matrix)::x,zs
  real(dp)::a(4,2)
  real(dp),allocatable::z(:,:),back(:,:)
  character(32)::action
  a=reshape([0._dp,1._dp,2._dp,3._dp,4._dp,0._dp,6._dp,7._dp],[4,2]);x=csr_from_dense(a)
  model%validate=.true.;model%accept_sparse=.true.
  model%func_dense_to_csr=>forward_ds;model%inverse_func_csr_to_dense=>inverse_sd
  call get_command_argument(1,action)
  select case(trim(action))
  case('forward_route');zs=model%fit_transform_to_csr(a);z=model%transform(a)
  case('inverse_route');zs=model%fit_transform_to_csr(a);zs=model%inverse_transform(zs)
  case('ambiguous_dense');model%func=>dense;call model%fit(a)
  case('ambiguous_sparse');model%func_csr=>sparse;model%func_csr_to_dense=>forward_sd;call model%fit(x)
  case('ambiguous_inverse_dense');model%inverse_func=>dense;model%inverse_func_dense_to_csr=>inverse_ds;call model%fit(a)
  case('ambiguous_inverse_sparse');model%inverse_func_csr=>sparse;call model%fit(a)
  case('roundtrip_storage');nullify(model%inverse_func_csr_to_dense);model%inverse_func_csr=>sparse;call model%fit(a)
  case('accept');model%accept_sparse=.false.;call model%fit(a)
  case('unset_ds');nullify(model%func_dense_to_csr);zs=model%transform_to_csr(a)
  case('unset_sd');z=model%transform_to_dense(x)
  end select
  if(len_trim(action)>0)error stop 'mixed function guard failed'
  zs=model%fit_transform_to_csr(a);back=model%inverse_to_dense(zs)
  call require(model%inverse_checked_.and.model%inverse_consistent_,'Dense-CSR-dense inverse cycle')
  call require(all(back==a),'Dense-CSR-dense values')
  copy=model;zs=copy%transform_to_csr(a)
  call require(associated(copy%func_dense_to_csr).and.associated(copy%inverse_func_csr_to_dense),'Mixed callbacks survive assignment')
  nullify(model%func_dense_to_csr,model%inverse_func_csr_to_dense)
  model%func_csr_to_dense=>forward_sd;model%inverse_func_dense_to_csr=>inverse_ds
  z=model%fit_transform_to_dense(x);zs=model%inverse_to_csr(z)
  call require(model%inverse_checked_.and.model%inverse_consistent_,'CSR-dense-CSR inverse cycle')
  call require(all(zs%data==x%data).and.all(zs%indices==x%indices),'CSR-dense-CSR values/structure')
  x=csr_from_dense(a,store_zeros=.true.);call model%fit(x)
  call require(.not.model%inverse_consistent_,'CSR roundtrip notices dropped explicit zero structure')
  print *, 'Mixed FunctionTransformer storage cycles and assignment: PASS'
contains
  function dense(input)result(output)
    real(dp),intent(in)::input(:,:)
    real(dp),allocatable::output(:,:)
    output=input
  end function
  function sparse(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    output=input
  end function
  function forward_ds(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(2*input)
  end function
  function inverse_ds(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(input/2)
  end function
  function forward_sd(input)result(output)
    type(csr_matrix),intent(in)::input
    real(dp),allocatable::output(:,:)
    output=2*input%to_dense()
  end function
  function inverse_sd(input)result(output)
    type(csr_matrix),intent(in)::input
    real(dp),allocatable::output(:,:)
    output=input%to_dense()/2
  end function
end program
