program test_ridge_cv_scoring
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use sklearn_linear_model,only:ridge
  use sklearn_metrics,only:mean_squared_error,r2_score
  implicit none
  type(ridge_cv)::model,automatic
  type(ridge)::fold
  real(dp)::x(8,2),y(8),w(8)
  real(dp),allocatable::pred(:)
  integer::i,j,k,train(7)
  do i=1,8
    x(i,:)=[real(i,dp)/3,sin(real(i,dp))];y(i)=2*x(i,1)-x(i,2)+cos(real(i,dp));w(i)=real(i,dp)/4
  enddo
  model%scoring='neg_mean_squared_error';model%store_cv_results=.true.;model%alphas=[.1_dp,2._dp]
  call model%fit(x,y,w)
  do j=1,2
    fold%alpha=model%alphas(j)
    do i=1,8
      train=pack([(k,k=1,8)],[(k/=i,k=1,8)])
      call fold%fit(x(train,:),y(train),w(train));pred=fold%predict(x(i:i,:))
      call require(abs(pred(1)-model%cv_results_(i,j))<1.e-10_dp,'explicit-scoring storage contains LOO predictions')
    enddo
    call require(abs(model%cv_scores_(j)+mean_squared_error(y,model%cv_results_(:,j),sample_weight=w))<1.e-13_dp, &
      'explicit weighted MSE uses scorer normalization')
  enddo
  model%scoring='r2';call model%fit(x,y,w)
  do j=1,2
    call require(abs(model%cv_scores_(j)-r2_score(y,model%cv_results_(:,j),sample_weight=w))<1.e-13_dp, &
      'weighted R2 scorer')
  enddo
  model%store_cv_results=.false.;model%cv=4;automatic%cv=4;automatic%alphas=model%alphas
  call model%fit(x,y,w);call automatic%fit(x,y,w)
  call require(all(model%cv_scores_==automatic%cv_scores_),'explicit-fold auto scoring defaults to R2')
  print *,'RidgeCV named scoring, prediction storage and explicit-fold R2 default native passed'
end program
