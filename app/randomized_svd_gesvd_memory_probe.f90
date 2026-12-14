program randomized_svd_gesvd_memory_probe
  use sklearn_randomized_svd,only:randomized_svd,randomized_svd_result
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::n=50000,p=100000,k=3
  type(csr_matrix)::a
  type(randomized_svd_result)::out
  real(dp)::eye(k,k)
  integer::i,mode
  a%n_rows=n;a%n_cols=p
  allocate(a%indptr(n+1),a%indices(3*n),a%data(3*n))
  do i=1,n
    a%indptr(i)=3*(i-1)+1
    a%indices(3*i-2:3*i)=[i,p-i+1,mod(17*i,p)+1]
    a%data(3*i-2:3*i)=[1._dp,.25_dp,sin(real(i,dp))]
  end do
  a%indptr(n+1)=3*n+1
  eye=0;do i=1,k;eye(i,i)=1;end do
  do mode=0,1
    out=randomized_svd(a,k,n_oversamples=2,n_iter=2,transpose=mode==1,random_state=42,svd_lapack_driver='gesvd')
    call require(all(shape(out%u)==[n,k]).and.all(shape(out%vt)==[k,p]),'large CSR SVD shape')
    call require(maxval(abs(matmul(transpose(out%u),out%u)-eye))<1.e-11_dp,'large CSR SVD left basis')
    call require(maxval(abs(matmul(out%vt,transpose(out%vt))-eye))<1.e-11_dp,'large CSR SVD right basis')
  end do
  print *,'large CSR public randomized SVD: PASS',n,p,k
end program
