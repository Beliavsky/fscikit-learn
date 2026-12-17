program test_oneclass_endpoint
 use sklearn_common,only:dp,require
 use sklearn_kernel_svm,only:one_class_svm
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(one_class_svm)::model,other
 type(csr_matrix)::sparse
 real(dp)::x(18,4),w(18)
 real(dp),allocatable::a(:),b(:)
 integer::i
 character(32)::mode
 call get_command_argument(1,mode)
 do i=1,18
  x(i,:)=[sin(real(i,dp)),cos(.3_dp*i),sin(.7_dp*i),cos(.9_dp*i)]
 end do
 w=1;w(18)=.2_dp;model%nu=1;model%gamma=.4_dp
 sparse=csr_from_dense(x)
 if(mode=='bounded')w=1
 if(mode=='zero')model%nu=0
 if(mode=='above')model%nu=1+epsilon(1._dp)
 if(mode/='')then
  call model%fit(x,w)
  error stop 'expected endpoint rejection'
 end if
 call model%fit(x,w);other=model
 call other%fit(sparse,w)
 a=model%score_samples(x);b=other%score_samples(sparse)
 call require(maxval(abs(a-b))<1.e-12_dp,'nu=1 dense/CSR raw scores')
 a=model%decision_function(x);b=other%decision_function(sparse)
 call require(maxval(abs(a-b))<1.e-12_dp,'nu=1 dense/CSR decisions')
 call require(abs(sum(model%dual_coef_)-sum(w))<1.e-12_dp,'nu=1 dual mass')
 call require(all(model%predict(3*x)==other%predict(csr_from_dense(3*x))),'nu=1 labels')
 call require(model%fit_status_==0.and.other%fit_status_==0,'nu=1 converged fit')
 print *,'OneClassSVM inclusive nu endpoint: PASS'
end program
