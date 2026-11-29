program test_randomized_svd_public
  use sklearn_randomized_svd,only:randomized_svd,randomized_svd_result
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(randomized_svd_result)::out,copy,other
  type(csr_matrix)::sparse
  type(legacy_random_state)::rng,expected
  real(dp)::a(7,4),eye(4,4),discard
  real(dp),allocatable::empty(:,:)
  integer::i,mode
  a=reshape([(sin(real(i*i,dp)),i=1,28)],[7,4]);eye=0
  do i=1,4;eye(i,i)=1;end do
  do mode=0,1
    out=randomized_svd(a,9,n_oversamples=0,n_iter=0,transpose=mode==1,random_state=42)
    call require(all(shape(out%u)==[7,4]).and.all(shape(out%vt)==[4,4]),'public SVD clipped output shapes')
    call require(maxval(abs(matmul(out%u*spread(out%s,1,7),out%vt)-a))<1.e-11_dp,'forced SVD reconstructs input')
    call require(maxval(abs(matmul(transpose(out%u),out%u)-eye))<1.e-11_dp,'public left orthonormality')
    sparse=csr_from_dense(a)
    other=randomized_svd(sparse,9,n_oversamples=0,n_iter=0,transpose=mode==1,random_state=42)
    call require(maxval(abs(out%s-other%s))<1.e-11_dp,'CSR singular spectrum')
  end do
  copy=out;out%u=0;call require(maxval(abs(copy%u))>0,'SVD result owns arrays')
  a=0;out=randomized_svd(a,4,n_iter=1)
  call require(maxval(abs(matmul(transpose(out%u),out%u)-eye))<1.e-12_dp,'zero matrix left completion')
  call require(maxval(abs(matmul(out%vt,transpose(out%vt))-eye))<1.e-12_dp,'zero matrix right completion')
  allocate(empty(7,0));out=randomized_svd(empty,2)
  call require(all(shape(out%u)==[7,0]).and.size(out%s)==0,'empty SVD')
  call seed_legacy_uint32(rng,4294967295_int64);expected=rng
  discard=rng%normal();discard=expected%normal()
  out=randomized_svd(a,2,n_oversamples=1,n_iter=1,transpose=.false.,random_state=rng)
  do i=1,12;discard=expected%normal();end do
  call require(rng%normal()==expected%normal(),'public SVD Gaussian continuation')
  out=randomized_svd(a,2,random_state=4294967295_int64)
  print *,'public randomized_svd dense/CSR, forced transpose, null completion and RNG: PASS'
end program
