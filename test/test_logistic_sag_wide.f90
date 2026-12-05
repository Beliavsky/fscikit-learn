program test_logistic_sag_wide
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_linear_model,only:logistic_regression
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  type(csr_matrix)::x
  type(logistic_regression)::model
  integer::y(128),i,mode
  x%n_rows=size(y);x%n_cols=200000
  allocate(x%indptr(size(y)+1),x%indices(2*size(y)),x%data(2*size(y)))
  do i=1,size(y)
    x%indptr(i)=2*i-1;x%indices(2*i-1:2*i)=[x%n_cols,1]
    x%data(2*i-1:2*i)=[sin(.3_dp*i),cos(.7_dp*i)];y(i)=mod(i,3)
  end do
  x%indptr(size(y)+1)=2*size(y)+1
  do mode=1,4
    model%solver='saga';if(mode==1)model%solver='sag'
    model%penalty='l2';if(mode==3)model%penalty='l1'
    if(mode==4)model%penalty='elasticnet'
    model%l1_ratio=.37_dp;model%random_state=17;model%max_iter=5
    model%warm_start=.true.;call model%fit(x,y)
    call require(all(ieee_is_finite(model%coef_)),'wide sparse SAG/SAGA finite coefficients')
    call require(all(model%coef_(:,2:x%n_cols-1)==0),'unused wide features remain zero')
    call model%fit(x,y)
    call require(all(ieee_is_finite(model%coef_)).and.model%score(x,y)>=0,'wide SAG/SAGA warm refit')
  end do
  print *,'Wide CSR logistic SAG/SAGA: PASS'
end program
