program test_column_mixed
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use sklearn_function_transformer,only:function_transformer
  use sklearn_feature_composition,only:column_transformer,composition_matrix
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(column_transformer)::model,copy
  type(function_transformer)::encoder,zero
  type(composition_matrix)::result,query
  type(csr_matrix)::x,large
  real(dp),allocatable::dense(:,:),actual(:,:),values(:)
  integer,allocatable::ptr(:),col(:)
  character(32)::mode
  integer::i
  call get_command_argument(1,mode)
  x=csr_from_arrays(2,3,[1,4,6],[2,1,1,3,1],[0._dp,2._dp,3._dp,4._dp,0._dp]);dense=x%to_dense()
  model%sparse_threshold=1
  allocate(model%transformers(1));model%transformers(1)%name='pick'
  model%transformers(1)%columns=[3,1,3];model%transformers(1)%action='passthrough'
  select case(trim(mode))
  case('unfitted')
    result=model%transform_mixed(x);stop 1
  case('threshold')
    model%sparse_threshold=2;result=model%fit_transform_mixed(x);stop 1
  case('threshold_nan')
    model%sparse_threshold=ieee_value(0._dp,ieee_quiet_nan);result=model%fit_transform_mixed(x);stop 1
  case('columns')
    model%transformers(1)%columns=[4];result=model%fit_transform_mixed(x);stop 1
  case('invalid_csr')
    x%indices(1)=4;result=model%fit_transform_mixed(x);stop 1
  case('selector_csr')
    deallocate(model%transformers(1)%columns);model%transformers(1)%selector=>select_dense
    result=model%fit_transform_mixed(x);stop 1
  case('selector_dense')
    deallocate(model%transformers(1)%columns);model%transformers(1)%selector_csr=>select_sparse
    result=model%fit_transform_mixed(dense);stop 1
  case('selectors')
    model%transformers(1)%selector_csr=>select_sparse;result=model%fit_transform_mixed(x);stop 1
  case('dense_query_stack')
    result=model%fit_transform_mixed(x);query=model%transform_mixed(dense);stop 1
  case('memory')
    allocate(ptr(100001),col(100000),values(100000));ptr=[(i,i=1,100001)];col=100000;values=1
    large=csr_from_arrays(100000,100000,ptr,col,values);model%transformers(1)%columns=[100000,1]
    result=model%fit_transform_mixed(large);query=model%transform_mixed(large)
    call require(result%is_sparse().and.query%sparse%nnz()==100000,'wide sparse columns')
    call require(result%n_cols()==2.and.all(query%sparse%data==1),'wide sparse selected values')
    print *,'mixed column memory PASS';stop
  end select
  if(len_trim(mode)==0)then
    result=model%fit_transform_mixed(x)
    call require(model%sparse_output_.and.result%sparse%nnz()==5,'raw sparse fit')
    call require(all(result%sparse%indices==[2,2,1,3,2]),'duplicate column gather order')
    call require(all(result%sparse%data==[2._dp,3._dp,4._dp,4._dp,0._dp]),'duplicate column gather values')
    query=model%transform_mixed(x);actual=query%to_dense()
    call require(query%is_sparse().and.query%sparse%nnz()==5,'fitted sparse decision retained')
    call require(all(actual==dense(:,[3,1,3])),'sparse query values')
    copy=model;query=copy%transform_mixed(x);call require(all(query%sparse%indices==result%sparse%indices),'owned graph assignment')
  end if
  encoder%func_dense_to_csr=>encode;encoder%func_csr=>encode_sparse;encoder%accept_sparse=.true.
  encoder%feature_names_out='one-to-one'
  model%transformers(1)%action='transform'
  if(allocated(model%transformers(1)%model))deallocate(model%transformers(1)%model)
  select case(trim(mode))
  case('empty_fit')
    allocate(model%transformers(1)%model,source=encoder)
    result=model%fit_transform_mixed(dense(:0,:));stop 1
  case('empty_query')
    allocate(model%transformers(1)%model,source=encoder);call model%fit(dense)
    result=model%transform_mixed(dense(:0,:));stop 1
  case('legacy_fit')
    allocate(model%transformers(1)%model,source=encoder);actual=model%fit_transform(dense);stop 1
  case('legacy_query')
    allocate(model%transformers(1)%model,source=encoder);call model%fit(dense)
    actual=model%transform(dense);stop 1
  case('overflow')
    deallocate(model%transformers);allocate(model%transformers(2));encoder%func_dense_to_csr=>wide
    do i=1,2
      model%transformers(i)%name=achar(iachar('a')+i-1);model%transformers(i)%columns=[1]
      allocate(model%transformers(i)%model,source=encoder)
    end do
    result=model%fit_transform_mixed(dense);stop 1
  case('empty_branch')
    deallocate(model%transformers);allocate(model%transformers(2));encoder%func_dense_to_csr=>empty_columns
    zero%func_dense_to_csr=>zeros
    do i=1,2
      model%transformers(i)%name=achar(iachar('a')+i-1);model%transformers(i)%columns=[1]
    end do
    allocate(model%transformers(1)%model,source=encoder);allocate(model%transformers(2)%model,source=zero)
    result=model%fit_transform_mixed(dense);stop 1
  end select
  allocate(model%transformers(1)%model,source=encoder)
  model%sparse_threshold=.5_dp;result=model%fit_transform_mixed(dense)
  call require(.not.result%is_sparse(),'density equality is dense')
  model%sparse_threshold=nearest(.5_dp,1._dp);result=model%fit_transform_mixed(dense)
  call require(result%is_sparse(),'density strictly below threshold is sparse')
  query=model%transform_mixed(dense);call require(query%is_sparse(),'sparse callback keeps fitted sparse route')
  call require(encoder%n_features_in_==0,'prototype remains unfitted')
  select type(fitted=>model%transformers_(1)%model)
  type is(function_transformer)
    call require(associated(fitted%func_dense_to_csr,encode).and.fitted%accept_sparse,'constructor clone keeps storage callbacks')
  end select
  model%sparse_threshold=0;result=model%fit_transform_mixed(dense);query=model%transform_mixed(x)
  call require(.not.query%is_sparse(),'fitted dense decision retained for CSR query')
  print *,'mixed column native lifecycle PASS'
contains
  function encode(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(2*input)
  end function
  function encode_sparse(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    output=input;output%data=2*input%data
  end function
  function wide(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_arrays(size(input,1),1200000000,[(i,i=1,size(input,1)+1)],[(1,i=1,size(input,1))],[(1._dp,i=1,size(input,1))])
  end function
  function empty_columns(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(input(:,:0))
  end function
  function zeros(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(0*input)
  end function
  subroutine select_dense(input,names,indices)
    use sklearn_feature_extraction,only:feature_string
    real(dp),intent(in)::input(:,:)
    type(feature_string),intent(in)::names(:)
    integer,allocatable,intent(out)::indices(:)
    indices=[size(input,2),1]
  end subroutine
  subroutine select_sparse(input,names,indices)
    use sklearn_feature_extraction,only:feature_string
    type(csr_matrix),intent(in)::input
    type(feature_string),intent(in)::names(:)
    integer,allocatable,intent(out)::indices(:)
    indices=[input%n_cols,1]
  end subroutine
end program
