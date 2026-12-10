program test_ridge_class_cv_scoring
  use sklearn_common,only:dp,require
  use sklearn_ridge_classification,only:ridge_classifier,ridge_classifier_cv
  use sklearn_metrics,only:accuracy_score
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite
  implicit none
  type(ridge_classifier_cv)::model
  type(ridge_classifier)::refit
  real(dp)::x(18,3),w(18),error
  real(dp),allocatable::decision(:,:)
  integer::y(18),keep(17),i,j,k,a
  do i=1,18
    x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
    y(i)=mod(i,2);w(i)=.5_dp+real(i,dp)/18
  enddo
  model%scoring='accuracy';model%store_cv_results=.true.;model%alphas=[.1_dp,1._dp,10._dp]
  call model%fit(x,y,w)
  call require(model%best_score_==1.and.model%alpha_==.1_dp,'source binary LOO identity coding selects first alpha')
  do a=1,3
    refit%alpha=model%alphas(a)
    do i=1,18
      keep=pack([(j,j=1,18)],[(j/=i,j=1,18)])
      call refit%fit(x(keep,:),y(keep),w(keep));decision=refit%decision_function(x(i:i,:))
      call require(abs(model%cv_results_(i,1,a)-decision(1,1))<1.e-9_dp,'named LOO stores original-scale predictions')
    enddo
  enddo
  model%scoring='roc_auc';call model%fit(x,y,w)
  call require(all(ieee_is_nan(model%cv_scores_)).and.model%alpha_==.1_dp,'one-class binary LOO ROC scores remain NaN')
  model%scoring='neg_mean_squared_error';call model%fit(x,y,w)
  call require(model%best_score_==0,'regression scorer evaluates source identity predictions')
  w(1)=0;model%scoring='accuracy';call model%fit(x,y,w)
  call require(model%best_score_==1.and.all(.not.ieee_is_finite(model%cv_results_(1,:,:))),'zero-weight LOO responses remain undefined')
  model%cv=3;model%store_cv_results=.false.;model%scoring='balanced_accuracy';call model%fit(x,y,w)
  call require(model%best_score_>=0.and.model%best_score_<=1,'explicit named classifier CV score')
  model%scoring='neg_log_loss';call model%fit(x,y,w)
  call require(all(ieee_is_nan(model%cv_scores_)).and.model%alpha_==.1_dp,'unavailable probability response yields NaN explicit folds')
  print *,'RidgeClassifierCV named scores, source identity coding, stored predictions and failure handling passed'
end program
