program function_csr
  use sklearn,only:dp,function_transformer
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(function_transformer)::model
  type(csr_matrix)::x,z
  x=csr_from_dense(reshape([0._dp,1._dp,2._dp,0._dp,3._dp,4._dp],[3,2]))
  model%validate=.true.;model%accept_sparse=.true.
  model%func_csr=>scale;model%inverse_func_csr=>undo
  z=model%fit_transform(x)
  print '(a,*(f8.3))','CSR function stored values:',z%data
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
