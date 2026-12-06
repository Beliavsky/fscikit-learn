program test_union_mixed
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_function_transformer,only:function_transformer
  use sklearn_feature_composition,only:feature_union,composition_matrix
  use sklearn_preprocessing,only:minmax_scaler
  implicit none
  type(feature_union)::model,nested,copy
  type(function_transformer)::encoder,bad
  type(minmax_scaler)::unsupported
  type(composition_matrix)::result,query
  type(csr_matrix)::x,large
  real(dp),allocatable::dense(:,:),actual(:,:)
  character(32)::mode
  integer::i
  integer,allocatable::ptr(:),col(:)
  real(dp),allocatable::values(:)
  call get_command_argument(1,mode)
  x=csr_from_arrays(2,3,[1,4,6],[2,1,1,3,1],[0._dp,2._dp,3._dp,4._dp,0._dp])
  dense=x%to_dense()
  allocate(model%transformer_list(2))
  do i=1,2
    model%transformer_list(i)%name=achar(iachar('a')+i-1)
    model%transformer_list(i)%action='passthrough'
  end do
  select case(trim(mode))
  case('unfitted')
    result=model%transform_mixed(x);stop 1
  case('unsupported')
    model%transformer_list(1)%action='transform';allocate(model%transformer_list(1)%model,source=unsupported)
    call model%fit(x);stop 1
  case('invalid_result')
    i=result%n_rows();stop 1
  case('invalid_result_both')
    allocate(result%dense(0,0));result%sparse=x
    i=result%n_rows();stop 1
  case('invalid_csr')
    x%indices(1)=4;result=model%fit_transform_mixed(x);stop 1
  case('overflow')
    large=csr_from_arrays(2,1200000000,[1,2,3],[1200000000,1],[1._dp,2._dp])
    result=model%fit_transform_mixed(large);stop 1
  case('memory')
    allocate(ptr(10001),col(10000),values(10000))
    ptr=[(i,i=1,10001)];col=1000000000;values=1
    large=csr_from_arrays(10000,1000000000,ptr,col,values)
    result=model%fit_transform_mixed(large)
    call require(result%n_cols()==2000000000.and.result%sparse%nnz()==20000,'large sparse union')
    query=model%transform_mixed(large)
    call require(all(query%sparse%data==1).and.query%sparse%nnz()==20000,'large sparse query')
    print *,'mixed union memory PASS';stop
  end select
  encoder%func_dense_to_csr=>encode;encoder%feature_names_out='one-to-one'
  if(trim(mode)=='row_mismatch')encoder%func_dense_to_csr=>wrong_rows
  model%transformer_list(1)%action='transform';allocate(model%transformer_list(1)%model,source=encoder)
  if(trim(mode)=='legacy_fit')then
    actual=model%fit_transform(dense);stop 1
  end if
  if(trim(mode)=='legacy_query')then
    call model%fit(dense);actual=model%transform(dense);stop 1
  end if
  if(trim(mode)=='row_mismatch')then
    result=model%fit_transform_mixed(dense);stop 1
  end if
  result=model%fit_transform_mixed(dense);actual=result%to_dense()
  call require(result%is_sparse().and.result%n_rows()==2.and.result%n_cols()==6,'mixed shape')
  call require(all(actual(:,1:3)==2*dense).and.all(actual(:,4:6)==dense),'mixed values')
  copy=model;query=copy%transform_mixed(dense);call require(all(query%to_dense()==actual),'owned assignment')
  deallocate(model%transformer_list(1)%model);model%transformer_list(1)%action='passthrough'
  result=model%fit_transform_mixed(x)
  call require(result%sparse%nnz()==10,'all CSR duplicates retained')
  call require(all(result%sparse%indices==[2,1,1,5,4,4,3,1,6,4]),'all CSR order retained')
  nested=model
  deallocate(model%transformer_list(1)%model);allocate(model%transformer_list(1)%model,source=nested)
  model%transformer_list(1)%action='transform'
  result=model%fit_transform_mixed(x);call require(result%n_cols()==9.and.result%sparse%nnz()==15,'recursive CSR union')
  model%transformer_list%action='drop'
  result=model%fit_transform_mixed(x)
  call require(.not.result%is_sparse().and.result%n_cols()==0.and.result%n_rows()==2,'all-drop dense output')
  print *,'mixed union native lifecycle PASS'
contains
  function encode(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(2*input)
  end function
  function wrong_rows(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(input(:1,:))
  end function
end program
