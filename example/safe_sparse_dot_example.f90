program safe_sparse_dot_example
  use sklearn,only:dp,safe_sparse_dot
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  real(dp)::a(2,2)
  real(dp),allocatable::dense(:,:)
  type(csr_matrix)::sparse,product
  a(1,:)=[1._dp,2._dp];a(2,:)=[3._dp,4._dp]
  sparse=csr_from_dense(a)
  call safe_sparse_dot(sparse,sparse,product)
  call safe_sparse_dot(sparse,sparse,dense)
  print *,'CSR stored entries:',product%nnz()
  print *,'Dense result first row:',dense(1,:)
  print *,'Dense result second row:',dense(2,:)
end program
