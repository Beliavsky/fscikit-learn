program test_recursive_sparse
  use sklearn,only:dp,rfe,rfecv,linear_regression,ridge,logistic_regression,bayesian_ridge,ransac_regressor, &
    csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
  use sklearn_common,only:require
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite
  implicit none
  type(rfe)::model,copy
  type(rfecv)::cv,dense_cv
  type(linear_regression)::ols
  type(ridge)::reg
  type(logistic_regression)::lr
  type(bayesian_ridge)::bayes
  type(ransac_regressor)::ransac
  type(csr_matrix)::a,q,zs
  type(csc_matrix)::c,inverse
  real(dp)::x(48,5),y(48),small(8,3),target(8),large(8)
  real(dp),allocatable::z(:,:),restored(:,:),saved(:),coef(:,:),prob(:,:),margin(:,:),prediction(:)
  integer::i,labels(48)
  character(32)::mode
  do i=1,48
    x(i,:)=[sin(real(i,dp)),cos(real(i*2,dp)),sin(real(i*3,dp)),cos(real(i*4,dp)),sin(real(i*5,dp))]
  enddo
  y=3*x(:,2)-2*x(:,4);labels=merge(9,-4,y>0)
  a=csr_from_dense(x);c=csc_from_csr(a);saved=a%data
  model%n_features_to_select=2
  lr%solver='lbfgs';lr%max_iter=500;lr%tol=1.e-10_dp
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('unfitted');prediction=model%predict(a);error stop 'unfitted sparse prediction accepted'
  case('bad_shape');q=a;q%n_cols=6;call model%fit(a,y,ols);prediction=model%predict(q);error stop 'feature mismatch accepted'
  case('bad_csr');a%indptr(1)=0;call model%fit(a,y,ols);error stop 'invalid sparse storage accepted'
  case('bad_target');call model%fit(c,y(:4),ols);error stop 'target length mismatch accepted'
  case('dense_only');call model%fit(a,y,bayes);error stop 'dense-only estimator used inherited OLS sparse fit'
  case('missing_importance');call model%fit(a,y,ransac);error stop 'unsupported auto importance accepted'
  end select
  zs=model%fit_transform(a,y,ols)
  call require(all(model%get_support_indices()==[2,4]),'CSR RFE selects informative columns')
  call require(all(zs%to_dense()==x(:,[2,4])),'CSR selected values')
  call require(maxval(abs(model%predict(c)-y))<1.e-8_dp,'mixed CSC regression query')
  call require(model%score(a,y)>.999999_dp,'sparse RFE regression score')
  inverse=model%inverse_transform(zs);restored=inverse%to_dense()
  call require(all(restored(:,[2,4])==x(:,[2,4])).and.count(restored(:,[1,3,5])/=0)==0,'sparse inverse zero columns')
  call require(all(a%data==saved).and..not.allocated(ols%coef_),'CSR caller and prototype are unchanged')
  copy=model;model%step=.5_dp;call model%fit(c,y,ols)
  call require(model%n_features_==2.and.copy%step==1,'CSC fitting and independent copy')
  reg%solver='lsqr';reg%alpha=.1_dp;reg%tol=1.e-10_dp;reg%max_iter=1000
  cv%cv=4;dense_cv%cv=4
  call cv%fit(c,y,reg);call dense_cv%fit(x,y,reg)
  call require(all(cv%support_.eqv.dense_cv%support_),'sparse/dense RFECV support')
  call require(all(cv%cv_results_%n_features==dense_cv%cv_results_%n_features),'sparse/dense RFECV path counts')
  call require(maxval(abs(cv%cv_results_%mean_test_score-dense_cv%cv_results_%mean_test_score))<1.e-8_dp,'sparse RFECV scores')
  call lr%fit(x,labels);coef=lr%coef_;lr%warm_start=.true.
  model%step=1;call model%fit(a,labels,lr)
  call require(model%score(c,labels)>.9_dp,'CSR RFE classification')
  prob=model%predict_proba(c);margin=model%decision_function(a)
  call require(maxval(abs(prob(:,2)-1/(1+exp(-margin(:,1)))))<1.e-12_dp,'sparse classifier responses')
  call require(all(lr%coef_==coef),'RFE cloning preserves fitted warm-start prototype')
  cv%step=2;cv%min_features_to_select=2;call cv%fit(a,labels,lr)
  call require(all(cv%cv_results_%n_features==[2,3,5]),'sparse RFECV nondivisible step path')
  do i=1,8
    small(i,:)=[real(i,dp),cos(real(i,dp)),sin(real(i,dp))];target(i)=real(i,dp)
  enddo
  cv=rfecv();cv%cv=8;q=csr_from_dense(small);call cv%fit(q,target,ols)
  call require(cv%n_features_==1.and.all(ieee_is_nan(cv%cv_results_%mean_test_score)), &
    'one-row RFECV folds preserve NaN scores and first argmax')
  call require(all(ieee_is_nan(cv%cv_results_%std_test_score)),'NaN RFECV deviations')
  model=rfe();model%n_features_to_select=3;large=1.e200_dp*small(:,1)
  call model%fit(small,large,ols)
  call require(all(ieee_is_finite(model%regression_estimator_%coef_)),'final fit does not square unused huge coefficients')
  print *,'Sparse RFE/RFECV: PASS'
end program
