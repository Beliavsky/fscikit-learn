program test_function_csr
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use sklearn_function_transformer,only:function_transformer
  use sklearn_feature_extraction,only:feature_string
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(function_transformer)::model,copy
  type(csr_matrix)::x,z,back,saved
  type(feature_string),allocatable::names(:)
  real(dp)::a(4,2)
  integer::i,forward_calls=0,inverse_calls=0
  character(32)::action
  a=reshape([0._dp,2._dp,3._dp,0._dp,5._dp,0._dp,7._dp,8._dp],[4,2])
  x=csr_from_dense(a);saved=x;call get_command_argument(1,action)
  model%validate=.true.;model%accept_sparse=.true.
  select case(trim(action))
  case('accept');model%accept_sparse=.false.;call model%fit(x)
  case('finite');x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
  case('empty');x=csr_from_arrays(0,2,[1],[integer::],[real(dp)::]);call model%fit(x)
  case('width');call model%fit(x);x%n_cols=3;z=model%transform(x)
  case('result');model%func_csr=>invalid;z=model%transform(x)
  end select
  if(len_trim(action)>0.and.action/='memory')error stop 'CSR function guard did not reject'
  model%func_csr=>scale;model%inverse_func_csr=>undo
  if(action=='memory')then
    x=csr_from_arrays(10000,1000000000,[(i,i=1,10001)],spread(1,1,10000), &
      [(real(mod(i,7),dp),i=1,10000)])
    z=model%fit_transform(x);back=model%inverse_transform(z)
    call require(model%n_features_in_==1000000000.and.model%inverse_consistent_,'Wide sparse metadata and inverse check')
    call require(all(back%data==x%data).and.all(back%indptr==x%indptr),'Wide CSR inverse preserves values/storage')
    print *, 'CSR FunctionTransformer memory: PASS';stop
  end if
  model%feature_names_out='one-to-one';z=model%fit_transform(x);back=model%inverse_transform(z)
  call require(model%inverse_checked_.and.model%inverse_consistent_,'CSR inverse callbacks are checked')
  call require(forward_calls==2.and.inverse_calls==2,'Fit checks one sample before full forward/inverse calls')
  call require(all(z%data==2*x%data).and.all(back%data==x%data),'CSR callback forward and inverse values')
  call require(all(x%data==saved%data).and.all(x%indices==saved%indices),'CSR callbacks preserve input buffers')
  names=model%get_feature_names_out();call require(size(names)==2.and.names(1)%text=='x0','CSR generated feature names')
  copy=model;z=copy%transform(x)
  call require(associated(copy%func_csr).and.all(z%data==2*x%data),'Assignment retains sparse callbacks')
  copy%inverse_func_csr=>expand;call copy%fit(x)
  call require(copy%inverse_consistent_,'Source sparse inverse comparison ignores column count')
  x%n_cols=3;back=model%inverse_transform(x)
  call require(back%n_cols==3,'Inverse validates but does not enforce fitted forward width')
  model%validate=.false.;model%accept_sparse=.false.;nullify(model%func_csr,model%inverse_func_csr)
  call model%fit(x);z=model%transform(x)
  call require(model%n_features_in_==3.and.all(z%data==x%data),'Unvalidated sparse identity accepts accept_sparse false')
  print *, 'CSR FunctionTransformer callbacks, inverse structure, validation and ownership: PASS'
contains
  function scale(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    forward_calls=forward_calls+1;output=input;output%data=2*input%data
  end function
  function undo(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    inverse_calls=inverse_calls+1;output=input;output%data=input%data/2
  end function
  function expand(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    output=input;output%n_cols=input%n_cols+1;output%data=input%data/2
  end function
  function invalid(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    output%n_cols=input%n_cols
  end function
end program
