program function_mixed
  use sklearn,only:dp,function_transformer
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(function_transformer)::model
  type(csr_matrix)::sparse
  real(dp)::x(3,2)
  real(dp),allocatable::roundtrip(:,:)
  x=reshape([0._dp,1._dp,2._dp,3._dp,0._dp,4._dp],[3,2])
  model%validate=.true.;model%accept_sparse=.true.
  model%func_dense_to_csr=>encode;model%inverse_func_csr_to_dense=>decode
  sparse=model%fit_transform_to_csr(x);roundtrip=model%inverse_to_dense(sparse)
  print '(a,i0)','Mixed function stored entries:',sparse%nnz()
  print '(a,l1)','Inverse consistency:',model%inverse_consistent_
contains
  function encode(input)result(output)
    real(dp),intent(in)::input(:,:)
    type(csr_matrix)::output
    output=csr_from_dense(2*input)
  end function
  function decode(input)result(output)
    type(csr_matrix),intent(in)::input
    real(dp),allocatable::output(:,:)
    output=input%to_dense()/2
  end function
end program
