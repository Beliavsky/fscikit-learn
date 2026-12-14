program test_randomized_svd_driver
 use sklearn,only:randomized_svd,randomized_svd_result
 use sklearn_common,only:dp,require
 use sklearn_economy_svd,only:economy_svd_right
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp)::x(7,4),identity(4,4)
 real(dp),allocatable::s(:),u(:,:),vt(:,:)
 type(randomized_svd_result)::out,default,explicit,other
 type(legacy_random_state)::first,second
 type(csr_matrix)::sparse
 logical::before(size(ieee_all)),after(size(ieee_all))
 integer::i,mode
 x=reshape([(sin(real(i*i,dp)),i=1,28)],[7,4]);identity=0
 do i=1,4;identity(i,i)=1;end do
 call ieee_get_flag(ieee_all,before)
 call economy_svd_right(x,s,vt,u,lapack_driver='gesvd')
 call ieee_get_flag(ieee_all,after)
 call require(all(before.eqv.after),'DGESVD preserves caller IEEE flags')
 call require(maxval(abs(matmul(u*spread(s,1,7),vt)-x))<1.e-12_dp,'DGESVD economy reconstruction')
 call require(maxval(abs(matmul(transpose(u),u)-identity))<1.e-12_dp,'DGESVD economy orthogonality')
 default=randomized_svd(x,4,random_state=42)
 explicit=randomized_svd(x,4,random_state=42,svd_lapack_driver='gesdd')
 call require(all(default%u==explicit%u).and.all(default%s==explicit%s).and.all(default%vt==explicit%vt),'omitted driver equals explicit gesdd')
 sparse=csr_from_dense(x)
 do mode=0,1
  out=randomized_svd(x,9,n_iter=0,n_oversamples=0,transpose=mode==1,random_state=42,svd_lapack_driver='gesvd')
  call require(all(shape(out%u)==[7,4]).and.all(shape(out%vt)==[4,4]),'gesvd clipped output shapes')
  call require(maxval(abs(matmul(out%u*spread(out%s,1,7),out%vt)-x))<1.e-11_dp,'gesvd forced orientation reconstructs input')
  other=randomized_svd(sparse,9,n_iter=0,n_oversamples=0,transpose=mode==1,random_state=42,svd_lapack_driver='gesvd')
  call require(maxval(abs(out%s-other%s))<1.e-11_dp,'gesvd dense and CSR spectra')
 end do
 call first%seed(42);second=first
 out=randomized_svd(x,2,random_state=first,svd_lapack_driver='gesvd')
 other=randomized_svd(x,2,random_state=second,svd_lapack_driver='gesdd')
 call require(first%normal()==second%normal(),'driver choice preserves Gaussian continuation')
 x=0;out=randomized_svd(x,4,svd_lapack_driver='gesvd')
 call require(all(out%s==0),'gesvd zero spectrum')
 call require(maxval(abs(matmul(out%vt,transpose(out%vt))-identity))<1.e-12_dp,'gesvd zero-matrix null basis')
 print *,'Randomized SVD gesvd option, dense/CSR, orientation, default and RNG: PASS'
end program
