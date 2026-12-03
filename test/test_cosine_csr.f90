program test_cosine_csr
  use sklearn_pairwise_measures,only:cosine_distances
  use sklearn_kernel_dispatch,only:pairwise_kernels
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  implicit none
  type(csr_matrix)::x,y
  real(dp),allocatable::d(:,:),a(:,:),b(:,:)
  real(dp)::expected
  x=csr_from_arrays(3,3,[1,4,5,5],[3,1,3,2],[1._dp,2._dp,1._dp,3._dp])
  y=csr_from_arrays(3,3,[1,2,3,3],[1,2],[2._dp,1._dp])
  expected=1-2/sqrt(6._dp)
  d=cosine_distances(x,y)
  call require(abs(d(1,1)-expected)<1.e-14_dp.and.d(2,2)==0.and.d(3,3)==1,'raw cosine products and zero cross rows')
  d=cosine_distances(x);call require(d(1,1)==0.and.d(3,3)==0,'sparse self diagonal is forced zero')
  d=cosine_distances(x,x);call require(d(3,3)==1,'explicit native y keeps cross identity convention')
  b=y%to_dense();d=cosine_distances(x,b)
  call require(abs(d(1,1)-expected)<1.e-14_dp,'mixed cosine keeps raw sparse normalization')
  a=x%to_dense();d=cosine_distances(a,y)
  call require(abs(d(1,1)-(1-1/sqrt(2._dp)))<1.e-14_dp,'dense side uses coalesced norm')
  call require(all(x%indices==[3,1,3,2]).and.all(x%data==[1._dp,2._dp,1._dp,3._dp]),'cosine caller storage preserved')
  x=csr_from_arrays(3,1000000000,[1,4,5,5],[1000000000,1,1000000000,7],[1._dp,2._dp,1._dp,3._dp])
  y=csr_from_arrays(3,1000000000,[1,2,3,3],[1,7],[2._dp,1._dp])
  d=cosine_distances(x,y)
  call require(abs(d(1,1)-expected)<1.e-14_dp.and.d(3,3)==1,'billion-feature cosine uses sparse index')
  d=pairwise_kernels(x,y,metric='linear')
  call require(d(1,1)==4.and.d(2,2)==3.and.count(d/=0)==2,'billion-feature linear products')
  d=pairwise_kernels(x,y,metric='polynomial',degree=2,gamma=1._dp,coef0=0._dp)
  call require(d(1,1)==16.and.d(2,2)==9,'billion-feature polynomial products')
  d=pairwise_kernels(x,y,metric='sigmoid',gamma=1._dp,coef0=0._dp)
  call require(abs(d(1,1)-tanh(4._dp))<1.e-14_dp,'billion-feature sigmoid products')
  d=pairwise_kernels(x,y,metric='rbf',gamma=1._dp)
  call require(abs(d(1,1)-exp(-2._dp))<1.e-14_dp,'billion-feature RBF retains raw squared norms')
  print *, 'Raw cosine CSR and billion-feature kernel products passed'
end program
