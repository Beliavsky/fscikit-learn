program test_ols_gelsd_memory
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:linear_regression
 implicit none
 integer,parameter::n=4,p=200000
 type(linear_regression)::model
 real(dp),allocatable::x(:,:),prediction(:,:)
 real(dp)::y(n,2)
 integer::i
 allocate(x(n,p));x=0
 do i=1,n
  x(i,i)=1;y(i,:)=[real(i,dp),-.5_dp*i]
 enddo
 model%fit_intercept=.false.;call model%fit(x,y);prediction=model%predict_matrix(x)
 call require(model%rank_==n.and.size(model%singular_)==n,'wide OLS fitted rank and economy singular values')
 call require(all(prediction==y).and.all(model%coef_matrix_(:,n+1:)==0),'wide OLS minimum norm prediction')
 print *,'DGELSD wide OLS memory: PASS'
end program
