program test_theil_storage_memory
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:theil_sen_regressor
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix,csc_from_csr
 implicit none
 integer,parameter::n=512,p=1000000
 type(theil_sen_regressor)::model
 type(csr_matrix)::csr
 type(csc_matrix)::csc
 real(dp),allocatable::pred(:)
 integer::i,k
 allocate(model%coef_(p));model%coef_=1;model%intercept_=.4_dp;model%n_features_in_=p
 csr%n_rows=n;csr%n_cols=p;allocate(csr%indptr(n+1),csr%indices(3*n),csr%data(3*n))
 do i=1,n
  k=3*i-2;csr%indptr(i)=k;csr%indices(k:k+2)=[1,p/2,p];csr%data(k:k+2)=[.25_dp,.5_dp,-.125_dp]
 enddo
 csr%indptr(n+1)=3*n+1
 pred=model%predict(csr);call require(all(pred==1.025_dp),'wide CSR query prediction')
 csc=csc_from_csr(csr);pred=model%predict(csc);call require(all(pred==1.025_dp),'wide CSC query prediction')
 print *,'TheilSen compressed query memory: PASS'
end program
