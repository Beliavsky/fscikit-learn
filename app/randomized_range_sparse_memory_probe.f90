program randomized_range_sparse_memory_probe
  use sklearn_randomized_range,only:randomized_range_finder
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::n=50000,p=100000,k=3
  type(csr_matrix)::a
  real(dp),allocatable::q(:,:)
  real(dp)::eye(k,k)
  integer::i
  a%n_rows=n;a%n_cols=p
  allocate(a%indptr(n+1),a%indices(3*n),a%data(3*n))
  do i=1,n
    a%indptr(i)=3*(i-1)+1
    a%indices(3*i-2:3*i)=[i,p-i+1,mod(17*i,p)+1]
    a%data(3*i-2:3*i)=[1._dp,.25_dp,sin(real(i,dp))]
  end do
  a%indptr(n+1)=3*n+1
  q=randomized_range_finder(a,k,2,'LU',42)
  call require(all(shape(q)==[n,k]),'large CSR range shape')
  eye=0;do i=1,k;eye(i,i)=1;end do
  call require(maxval(abs(matmul(transpose(q),q)-eye))<1.e-11_dp,'large CSR basis orthonormal')
  print *,'large CSR randomized range: PASS',n,p,k
end program
