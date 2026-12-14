program test_randomized_eigsh
  use sklearn,only:dp,randomized_eigsh,randomized_eigsh_result,csr_matrix
  use sklearn_sparse,only:csr_from_dense,csr_from_arrays
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_common,only:require
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(randomized_eigsh_result)::out,other,copy
  type(legacy_random_state)::rng,expected
  type(csr_matrix)::sparse
  real(dp)::a(8,8),eye(8,8),discard
  real(dp),allocatable::empty(:,:)
  integer::i
  a=0;eye=0
  do i=1,8
    a(i,i)=(-1._dp)**i*(9-i);eye(i,i)=1
  end do
  out=randomized_eigsh(a,8,random_state=42)
  call require(maxval(abs(matmul(a,out%eigenvectors)-out%eigenvectors*spread(out%eigenvalues,1,8)))<1.e-11_dp, &
    'signed randomized eigensystem residual')
  call require(maxval(abs(matmul(transpose(out%eigenvectors),out%eigenvectors)-eye))<1.e-11_dp,'eigenvectors orthonormal')
  call require(maxval(abs(out%eigenvalues-[-8._dp,7._dp,-6._dp,5._dp,-4._dp,3._dp,-2._dp,1._dp]))<1.e-11_dp, &
    'eigenvalues selected by magnitude, retain negative signs')
  sparse=csr_from_dense(a);other=randomized_eigsh(sparse,12,random_state=42_int64)
  call require(size(other%eigenvalues)==8,'oversized components clipped')
  call require(maxval(abs(other%eigenvalues-out%eigenvalues))<1.e-11_dp,'CSR signed spectrum')
  copy=out;out%eigenvectors=0
  call require(maxval(abs(copy%eigenvectors))>0,'eigensystem result owns its arrays')
  call rng%seed(42);expected=rng
  discard=rng%normal();discard=expected%normal()
  out=randomized_eigsh(a,2,n_oversamples=1,n_iter=1,power_iteration_normalizer='QR',random_state=rng)
  do i=1,24;discard=expected%normal();end do
  call require(rng%normal()==expected%normal(),'mutable eigensolver Gaussian continuation')
  a=0;out=randomized_eigsh(a,8)
  call require(all(out%eigenvalues==0),'zero eigenvalues')
  call require(maxval(abs(matmul(transpose(out%eigenvectors),out%eigenvectors)-eye))<1.e-11_dp,'zero orthonormal basis')
  allocate(empty(0,0));out=randomized_eigsh(empty,2)
  call require(size(out%eigenvalues)==0.and.all(shape(out%eigenvectors)==[0,0]),'empty eigensystem')
  print *,'randomized_eigsh signed dense/CSR spectra, null basis, clipping and RNG: PASS'
end program
