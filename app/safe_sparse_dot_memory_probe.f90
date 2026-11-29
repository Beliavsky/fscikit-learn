program safe_sparse_dot_memory_probe
  use sklearn_sparse_dot,only:safe_sparse_dot
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  implicit none
  integer,parameter::n=50000,k=100000,p=40000
  type(csr_matrix)::a,b,c
  real(dp),allocatable::x(:,:,:),out(:,:,:)
  integer::i
  a%n_rows=n;a%n_cols=k;b%n_rows=k;b%n_cols=p
  allocate(a%indptr(n+1),a%indices(2*n),a%data(2*n))
  allocate(b%indptr(k+1),b%indices(2*k),b%data(2*k))
  do i=1,n
    a%indptr(i)=2*i-1;a%indices(2*i-1:2*i)=[i,i+1];a%data(2*i-1:2*i)=[1._dp,.5_dp]
  end do
  a%indptr(n+1)=2*n+1
  do i=1,k
    b%indptr(i)=2*i-1;b%indices(2*i-1:2*i)=[mod(i,p)+1,mod(i+17,p)+1]
    b%data(2*i-1:2*i)=[1._dp,.25_dp]
  end do
  b%indptr(k+1)=2*k+1
  call safe_sparse_dot(a,b,c)
  call require(c%nnz()>0.and.c%nnz()<=4*n,'large CSR dot storage bound')
  call require(abs(sum(c%data)-n*1.875_dp)<1.e-9_dp,'large CSR dot value sum')
  allocate(x(2,k,3));x=1
  call safe_sparse_dot(a,x,out)
  call require(all(shape(out)==[n,2,3]).and.all(out==1.5_dp),'large CSR by tensor')
  deallocate(x);allocate(x(2,3,k));x=1
  call safe_sparse_dot(x,b,out)
  call require(all(shape(out)==[2,3,p]).and.abs(sum(out)-k*7.5_dp)<1.e-9_dp,'large tensor by CSR')
  print *,'large safe_sparse_dot: PASS',n,k,p
end program
