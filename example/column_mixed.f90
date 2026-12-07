program column_mixed
  use sklearn,only:dp,column_transformer,function_transformer,composition_matrix
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(column_transformer)::model
  type(function_transformer)::encoder
  type(composition_matrix)::result
  type(csr_matrix)::x
  real(dp)::dense(3,3)
  dense=reshape([0._dp,1._dp,0._dp,0._dp,0._dp,2._dp,0._dp,0._dp,0._dp],[3,3]);x=csr_from_dense(dense)
  encoder%func_csr=>double_sparse
  allocate(model%transformers(1));model%transformers(1)%name='scaled';model%transformers(1)%columns=[1,2]
  allocate(model%transformers(1)%model,source=encoder)
  model%sparse_threshold=1
  result=model%fit_transform_mixed(x)
  print '(a,l1)','Column sparse output:',result%is_sparse()
  print '(a,i0)','Column output width:',result%n_cols()
contains
  function double_sparse(input)result(output)
    type(csr_matrix),intent(in)::input
    type(csr_matrix)::output
    output=input;output%data=2*input%data
  end function
end program
