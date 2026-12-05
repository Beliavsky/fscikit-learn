program test_sparse_permutations
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_dense,csc_from_csr,csr_from_csc,csr_active_prefix
  use sklearn_sparse_permutations,only:inplace_swap_row,inplace_swap_column
  implicit none
  type(csr_matrix)::x,original,prefix
  type(csc_matrix)::column
  real(dp)::a(3,3),expected(3,3)
  real(dp),allocatable::actual(:,:)
  integer::i
  a(1,:)=[1,2,3];a(2,:)=[4,5,6];a(3,:)=[7,8,9]
  x=csr_from_dense(a);original=x
  call inplace_swap_row(x,1,-1);call inplace_swap_row(x,-1,1)
  call require(all(x%indptr==original%indptr).and.all(x%indices==original%indices).and.all(x%data==original%data), &
    'distinct row swap is an exact raw-storage involution')
  call inplace_swap_column(x,1,-1);call inplace_swap_column(x,-1,1)
  call require(all(x%indices==original%indices).and.all(x%data==original%data),'column swaps retain data and restore indices')
  call inplace_swap_row(x,2,2)
  call require(size(x%data)==12.and.x%nnz()==9.and.x%indptr(4)==10,'Source equal-row duplication retains inactive trailing capacity')
  prefix=csr_active_prefix(x);actual=prefix%to_dense();expected=a;expected(3,:)=a(2,:)
  call require(all(actual==expected),'equal-row Source logical prefix is preserved')
  call inplace_swap_column(x,1,3);call inplace_swap_column(x,1,3)
  call require(size(x%data)==12,'subsequent swaps accept and preserve inactive capacity')
  column=csc_from_dense(a);call inplace_swap_column(column,2,2)
  expected=a;expected(:,3)=a(:,2);actual=column%to_dense()
  call require(size(column%data)==12.and.column%nnz()==9.and.all(actual==expected),'CSC equal-column Source behavior')
  x=csr_from_csc(column);column=csc_from_csr(x);actual=column%to_dense()
  call require(all(actual==expected).and.size(column%data)==9,'format conversion retains active storage and drops capacity')
  ! Tall, wide sparse input: no dense matrix is needed for permutations.
  x%n_rows=100000;x%n_cols=200000
  deallocate(x%indptr,x%indices,x%data)
  allocate(x%indptr(100001),x%indices(100000),x%data(100000))
  x%indptr=[(i,i=1,100001)];x%indices=200000;x%data=0
  call inplace_swap_row(x,1,100000);call inplace_swap_column(x,1,200000)
  call require(all(x%indices==1).and.size(x%data)==100000,'large sparse swaps preserve structural zero slots')
  column=csc_from_csr(x);x=csr_from_csc(column)
  call require(size(x%data)==100000.and.all(x%indices==1),'large sparse format conversion remains sparse')
  print *,'Sparse CSR/CSC swaps, Source self-swap capacity, conversion and large-shape checks: PASS'
end program
