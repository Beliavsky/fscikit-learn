program sparse_permutations_example
  use sklearn,only:dp,csc_matrix,csr_matrix,csc_from_dense,csr_from_csc,csr_active_prefix,inplace_swap_row,inplace_swap_column
  implicit none
  type(csc_matrix)::column
  type(csr_matrix)::row,compact
  real(dp)::a(3,3),expected(3,3)
  real(dp),allocatable::actual(:,:)
  a(1,:)=[1,2,3];a(2,:)=[4,5,6];a(3,:)=[7,8,9]
  column=csc_from_dense(a)
  call inplace_swap_row(column,1,-1);call inplace_swap_column(column,2,2)
  expected(1,:)=[7,8,8];expected(2,:)=[4,5,5];expected(3,:)=[1,2,2]
  actual=column%to_dense()
  if(any(actual/=expected).or.column%nnz()/=9.or.size(column%data)/=12)error stop 'incorrect Source CSC swap'
  print *,'Sparse CSC swap:',column%nnz(),size(column%data)
  row=csr_from_csc(column)
  call inplace_swap_row(row,2,-1);call inplace_swap_row(row,1,1)
  compact=csr_active_prefix(row);actual=compact%to_dense()
  expected(2,:)=[7,8,8];expected(3,:)=[1,2,2]
  if(any(actual/=expected).or.row%nnz()/=9.or.size(row%data)/=12)error stop 'incorrect Source CSR prefix'
  print *,'Sparse CSR prefix:',compact%nnz(),size(compact%data)
end program
