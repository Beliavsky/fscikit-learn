program test_ridge_cv_evr
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use sklearn_linear_model,only:ridge
  use sklearn_sparse,only:csr_from_dense
  use sklearn_csc,only:csc_from_dense
  use,intrinsic::ieee_exceptions
  implicit none
  type(ridge_cv)::model
  type(ridge)::leaveout
  real(dp)::x(7,2),y(7),w(7),xcopy(7,2),ycopy(7),wcopy(7),expected(7,3),prediction(1)
  real(dp)::alphas(3)=[.1_dp,1._dp,10._dp]
  integer::i,j,k,train(6)
  logical::flags_before(5),flags_after(5),halt_before(5),halt_after(5)
  do i=1,7
    x(i,:)=[real(i,dp)/3,sin(real(i,dp))];y(i)=2*x(i,1)-x(i,2)+cos(real(i,dp));w(i)=.5_dp+i/7._dp
  end do
  xcopy=x;ycopy=y;wcopy=w
  model%alphas=alphas;model%gcv_mode='eigen';model%store_cv_results=.true.
  call ieee_get_flag(ieee_all,flags_before);call ieee_get_halting_mode(ieee_all,halt_before)
  call model%fit(x,y,w)
  call ieee_get_flag(ieee_all,flags_after);call ieee_get_halting_mode(ieee_all,halt_after)
  call require(all(flags_before.eqv.flags_after).and.all(halt_before.eqv.halt_after),'RidgeCV EVR preserves IEEE status')
  leaveout%solver='cholesky'
  do j=1,3
    leaveout%alpha=alphas(j)
    do i=1,7
      train=pack([(k,k=1,7)],[(k/=i,k=1,7)])
      call leaveout%fit(x(train,:),y(train),sample_weight=w(train))
      prediction=leaveout%predict(x(i:i,:));expected(i,j)=w(i)*(y(i)-prediction(1))**2
    end do
  end do
  call require(maxval(abs(model%cv_results_-expected))<1.e-9_dp,'RidgeCV EVR agrees with independent leave-one-out fits')
  call require(maxval(abs(model%cv_scores_+sum(expected,dim=1)/7))<1.e-9_dp,'RidgeCV candidate means')
  call require(model%alpha_==alphas(minloc(sum(expected,dim=1),dim=1)),'RidgeCV selected alpha')
  call require(all(x==xcopy).and.all(y==ycopy).and.all(w==wcopy),'RidgeCV inputs preserved')
  call model%fit(csc_from_dense(x),y,w)
  call require(maxval(abs(model%cv_results_-expected))<1.e-9_dp,'CSC eigen leave-one-out fits')
  model%gcv_mode='svd';call model%fit(csr_from_dense(x),y,w)
  call require(maxval(abs(model%cv_results_-expected))<1.e-9_dp,'CSR covariance EVR leave-one-out fits')
  model%gcv_mode='eigen'
  call model%fit(x(:,:1),y,w)
  call require(size(model%coef_)==1.and.model%n_features_in_==1.and.model%solver_=='eigen','RidgeCV narrow refit state')
  print *,'RidgeCV LAPACK EVR, independent LOO fits, weighted results, IEEE and refit: PASS'
end program
