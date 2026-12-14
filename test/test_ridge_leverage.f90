program test_ridge_leverage
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_ridge_leverage,only:ridge_batch_product,ridge_batch_diagonal,ridge_sparse_leverage
  use,intrinsic::ieee_arithmetic,only:ieee_is_negative
  implicit none
  real(dp)::x(3,2),a(2,2),ai(3,3),means(2),scale(3),empty(0,2)
  real(dp),allocatable::y(:,:),diag(:)
  type(csr_matrix)::s
  x=reshape([1._dp,3._dp,5._dp,2._dp,4._dp,6._dp],[3,2]);a=0;a(1,1)=2;a(2,2)=3
  y=ridge_batch_product(x,a)
  call require(all(y(:,1)==2*x(:,1)).and.all(y(:,2)==3*x(:,2)),'analytic batch product')
  diag=ridge_batch_diagonal(x,a)
  call require(all(diag==[14._dp,66._dp,158._dp]),'analytic leverage diagonal')
  s=csr_from_dense(x);means=[1._dp,2._dp];scale=[1._dp,2._dp,3._dp]
  diag=ridge_sparse_leverage(s,a,means,scale,.false.)
  call require(all(diag==[14._dp,66._dp,158._dp]),'sparse batches and singleton final batch')
  ai=0;ai(1,1)=2;ai(2,2)=3;ai(3,3)=1
  diag=ridge_sparse_leverage(s,ai,means,scale,.true.)
  call require(all(diag==[1._dp,6._dp,17._dp]),'weighted centered batches and intercept column')
  s=csr_from_arrays(1,2,[1,4],[2,1,2],[1._dp,3._dp,3._dp])
  diag=ridge_sparse_leverage(s,a,means,[1._dp],.false.)
  call require(all(diag==[66._dp]),'unsorted duplicate sparse entries are coalesced before product')
  diag=ridge_batch_diagonal(empty,a);call require(size(diag)==0,'empty batch diagonal')
  diag=ridge_batch_diagonal(reshape([-0._dp],[1,1]),reshape([-1._dp],[1,1]))
  call require(diag(1)==0.and..not.ieee_is_negative(diag(1)),'positive-zero reduction identity')
  print *,'Ridge leverage batches, centered intercept, duplicate storage and empty inputs: PASS'
end program
