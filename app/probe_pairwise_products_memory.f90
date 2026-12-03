program probe_pairwise_products_memory
  use sklearn_pairwise_products,only:linear_kernel_csr,cosine_similarity_csr
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::n=1000000
  type(csr_matrix)::x,z
  integer::i
  x%n_rows=n;x%n_cols=1000000000
  allocate(x%indptr(n+1),x%indices(n),x%data(n))
  do i=1,n
    x%indptr(i)=i;x%indices(i)=i
  end do
  x%indptr(n+1)=n+1;x%data=1
  z=linear_kernel_csr(x)
  call require(z%n_rows==n.and.z%n_cols==n.and.z%nnz()==n,'million-row sparse linear result')
  call require(all(z%indptr==x%indptr).and.all(z%indices==x%indices).and.all(z%data==1),'sparse linear identity')
  z=cosine_similarity_csr(x)
  call require(z%nnz()==n.and.all(z%indices==x%indices).and.all(z%data==1),'million-row sparse cosine identity')
  print *, 'Million-row billion-feature sparse products passed'
end program
