program randomized_eigsh_memory_probe
  use sklearn_randomized_eigsh,only:randomized_eigsh,randomized_eigsh_result
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  integer,parameter::n=50000
  integer::ptr(n+1),i
  type(csr_matrix)::x
  type(randomized_eigsh_result)::out
  real(dp),allocatable::residual(:,:)
  real(dp)::eye(3,3)
  ptr=5
  do i=1,4;ptr(i)=i;end do
  x=csr_from_arrays(n,n,ptr,[1,2,3,4],[-9._dp,7._dp,5._dp,-3._dp])
  out=randomized_eigsh(x,3,n_iter=3,random_state=42)
  call require(maxval(abs(out%eigenvalues-[-9._dp,7._dp,5._dp]))<1.e-9_dp,'large sparse signed spectrum')
  residual=-out%eigenvectors*spread(out%eigenvalues,1,n)
  do i=1,4
    residual(i,:)=residual(i,:)+x%data(i)*out%eigenvectors(i,:)
  end do
  call require(maxval(abs(residual))<1.e-9_dp,'large sparse eigen residual')
  eye=0;do i=1,3;eye(i,i)=1;end do
  call require(maxval(abs(matmul(transpose(out%eigenvectors),out%eigenvectors)-eye))<1.e-9_dp,'large sparse orthonormality')
  print *,'Large sparse randomized eigensolver: PASS'
end program
