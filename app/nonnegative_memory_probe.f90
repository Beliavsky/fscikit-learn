program nonnegative_memory_probe
  use sklearn_nonnegative,only:make_nonnegative
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::n=100000,m=100000000
  integer::i
  integer,allocatable::ptr(:),cols(:)
  real(dp),allocatable::data(:)
  type(csr_matrix)::a,b
  allocate(ptr(n+1),cols(3*n),data(3*n))
  do i=1,n
    ptr(i)=3*i-2;cols(3*i-2:3*i)=[m,m,1];data(3*i-2:3*i)=[-2._dp,3._dp,0._dp]
  end do
  ptr(n+1)=3*n+1;a=csr_from_arrays(n,m,ptr,cols,data);call make_nonnegative(a,b)
  call require(a%nnz()==2*n.and.b%nnz()==2*n,'large CSR duplicate reduction')
  call require(all(a%data(1:2*n:2)==0).and.all(a%data(2:2*n:2)==1),'large canonical sums')
  call require(all(a%indices(1:2*n:2)==1).and.all(a%indices(2:2*n:2)==m),'large sorted indices')
  call require(all(a%indptr==[(2*i-1,i=1,n+1)]),'large compact pointers')
  call require(all(a%data==b%data).and.all(a%indices==b%indices).and.all(a%indptr==b%indptr),'large owned copy')
  print *,'large nonnegative: PASS',n,m,3*n,2*n
end program
