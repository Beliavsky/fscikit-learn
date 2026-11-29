program test_hist_validation
  use sklearn_resampling, only: shuffle_split,index_split
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_legacy_rng, only: legacy_random_state,seed_legacy_uint32
  use sklearn_common, only: dp,require
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan,ieee_is_finite
  implicit none
  type(hist_gradient_boosting_regressor) :: reg,copy,counted
  type(hist_gradient_boosting_classifier) :: clf
  type(shuffle_split) :: splitter
  type(index_split), allocatable :: folds(:)
  type(legacy_random_state) :: rng
  integer(int64) :: seed
  real(dp) :: x(40,3),saved(40,3),y(40),w(40)
  real(dp), allocatable :: probabilities(:,:)
  integer :: i,labels(40)
  do i=1,40
    x(i,:)=[real(i,dp),sin(real(i,dp)),cos(real(i,dp))]
    labels(i)=merge(-3,7,mod(i,2)==0)
  end do
  call rng%seed(0);seed=rng%raw_uint32();call seed_legacy_uint32(rng,seed)
  splitter%n_splits=1;splitter%test_size=.25_dp;folds=splitter%split(40,rng_state=rng)
  x(folds(1)%test,1)=1.e8_dp;y=2;y(folds(1)%test)=20;saved=x
  reg%early_stopping=.true.;reg%validation_fraction=.25_dp;reg%n_iter_no_change=3
  reg%max_iter=10;reg%min_samples_leaf=1;reg%max_features=.45_dp
  call reg%fit(x,y)
  call require(reg%baseline_prediction_(1)==2,'held-out targets do not affect baseline')
  call require(maxval(reg%bin_mapper_%bin_thresholds_(1)%values)<100,'bin mapper fits training rows only')
  call require(reg%n_iter_==3.and.reg%early_stopped_,'constant held-out loss stops after patience')
  call require(size(reg%validation_score_)==4.and.all(reg%validation_score_==-162), &
    'validation scores include intercept-only prediction')
  call require(all(reg%train_score_==0),'training score uses training targets')
  call require(all(x==saved),'holdout fitting preserves caller data')
  copy=reg;copy%warm_start=.true.;copy%max_iter=5;call copy%fit(x,y)
  call require(copy%n_iter_==4.and.size(copy%validation_score_)==5,'warm fit continues validation history')
  counted%early_stopping=.true.;counted%validation_count=10;counted%n_iter_no_change=3
  counted%max_iter=10;counted%min_samples_leaf=1
  call counted%fit(x,y)
  call require(all(counted%validation_score_==reg%validation_score_),'absolute count overrides default fraction')
  reg%early_stopping=.false.;reg%validation_count=1000;call reg%fit(x,y)
  call require(size(reg%train_score_)==0.and.size(reg%validation_score_)==0,'disabled stopping ignores holdout size')
  call require(size(copy%validation_score_)==5,'refitting one estimator preserves copied histories')
  reg=hist_gradient_boosting_regressor();reg%early_stopping=.true.;reg%validation_fraction=.25_dp
  reg%n_iter_no_change=3;reg%max_iter=10;reg%min_samples_leaf=1;y=2;y(folds(1)%test(1))=1.e308_dp;w=1
  call reg%fit(x,y,w)
  call require(reg%n_iter_==3.and.all(.not.ieee_is_finite(reg%validation_score_)), &
    'overflowing held-out squared losses retain IEEE infinity')
  w(folds(1)%test(1))=0;call reg%fit(x,y,w)
  call require(reg%n_iter_==3.and.all(ieee_is_nan(reg%validation_score_)), &
    'zero-weight infinite validation losses retain source NaN stopping behavior')
  clf%early_stopping=.true.;clf%validation_fraction=.25_dp;clf%max_iter=4;clf%min_samples_leaf=1
  call clf%fit(x,labels);probabilities=clf%predict_proba(x)
  call require(size(clf%validation_score_)==clf%n_iter_+1,'classification keeps validation scores')
  call require(maxval(abs(sum(probabilities,dim=2)-1))<1.e-15_dp,'stratified holdout classifier probabilities')
  print *, 'Histogram validation holdout: PASS'
end program
