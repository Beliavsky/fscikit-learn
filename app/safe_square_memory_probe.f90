program safe_square_memory_probe
  use sklearn_safe_square,only:safe_sqr,safe_sqr_inplace
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::n=100000,m=100000000
  integer::i
  integer,allocatable::ptr(:),cols(:)
  real(dp),allocatable::data(:)
  type(csr_matrix)::a,b
  allocate(ptr(n+1),cols(2*n),data(2*n))
  do i=1,n
    ptr(i)=2*i-1;cols(2*i-1:2*i)=[m,m];data(2*i-1:2*i)=[-3._dp,0._dp]
  end do
  ptr(n+1)=2*n+1;a=csr_from_arrays(n,m,ptr,cols,data);b=safe_sqr(a)
  call require(all(b%data(1:2*n:2)==9).and.all(b%data(2:2*n:2)==0),'large owned CSR squares')
  call require(all(a%data==data).and.all(b%indices==cols).and.all(b%indptr==ptr),'large unchanged storage')
  call safe_sqr_inplace(a)
  call require(all(a%data==b%data).and.all(a%indices==cols).and.all(a%indptr==ptr),'large in-place CSR')
  print *,'large safe square: PASS',n,m,2*n
end program
