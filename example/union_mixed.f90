program union_mixed
  use sklearn,only:dp,feature_union,function_transformer,composition_matrix
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(feature_union)::model
  type(function_transformer)::encoder
  type(composition_matrix)::result
  real(dp)::x(3,2)
  x=reshape([0._dp,1._dp,2._dp,3._dp,0._dp,4._dp],[3,2])
  encoder%func_dense_to_csr=>encode;encoder%feature_names_out='one-to-one'
  allocate(model%transformer_list(2))
  model%transformer_list(1)%name='encoded';allocate(model%transformer_list(1)%model,source=encoder)
  model%transformer_list(2)%name='original';model%transformer_list(2)%action='passthrough'
  result=model%fit_transform_mixed(x)
  print '(a,l1)','Union sparse output:',result%is_sparse()
  print '(a,i0)','Union output columns:',result%n_cols()
contains
  function encode(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(2*input)
  end function
end program
