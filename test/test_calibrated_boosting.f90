program test_calibrated_boosting
  use sklearn_common, only: dp,require
  use sklearn_calibrated_classifier, only: calibrated_classifier_cv
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_classifier
  use sklearn_classic_gradient_boosting, only: gradient_boosting_classifier
  use sklearn_frozen, only: frozen_estimator
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan
  implicit none
  type(hist_gradient_boosting_classifier), target :: hist,single
  type(gradient_boosting_classifier) :: classic
  type(calibrated_classifier_cv) :: model
  type(frozen_estimator) :: frozen
  real(dp) :: x(48,3),missing(48,3),w(48)
  real(dp), allocatable :: probability(:,:)
  integer :: y(48),i,j
  do i=1,48
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,3),dp)]
    y(i)=mod(i-1,3)*7-5
  end do
  missing=x;missing(3,1)=ieee_value(0._dp,ieee_quiet_nan);w=1;w(1)=0
  hist%max_iter=8;hist%min_samples_leaf=3;hist%max_bins=16
  hist%categorical_indices=[3];hist%warm_start=.true.
  call hist%fit(x,y,w);hist%max_iter=4
  model%cv=3;call model%fit(missing,y,hist,w)
  probability=model%predict_proba(missing)
  call require(maxval(abs(sum(probability,dim=2)-1))<2.e-14_dp,'histogram calibration probabilities normalize')
  do j=1,3
    select type(child=>model%calibrated_classifiers_(j)%estimator_)
    type is(hist_gradient_boosting_classifier)
      call require(child%n_iter_==4,'calibration fold gets a fresh histogram template')
    end select
  end do
  call require(hist%n_iter_==8,'calibration preserves fitted caller template')
  model%ensemble=.false.;model%method='isotonic';call model%fit(missing,y,hist,w)
  call require(size(model%calibrated_classifiers_)==1,'single full-data refit calibration')
  model%prefit=.true.;call model%fit(missing,y,hist,w)
  frozen%estimator=>hist
  call model%fit(missing,y,frozen,w)
  call require(hist%n_iter_==8,'frozen prefit calibration leaves tree count unchanged')
  classic%n_estimators=8;classic%max_depth=2;classic%warm_start=.true.
  call classic%fit(x,y,w);classic%n_estimators=4
  model%prefit=.false.;model%ensemble=.true.;model%method='sigmoid';call model%fit(x,y,classic,w)
  probability=model%predict_proba(x)
  call require(size(probability,2)==3.and.classic%n_estimators_==8,'classic calibration and caller preservation')
  single%max_iter=3;single%min_samples_leaf=3
  call model%fit(missing,0*y,single)
  probability=model%predict_proba(missing)
  call require(size(probability,2)==1.and.all(probability==1),'single-class histogram calibration')
  call single%fit(missing,0*y);model%prefit=.true.;call model%fit(missing,0*y,single)
  probability=model%predict_proba(missing)
  call require(all(probability==1),'single-class prefit calibration')
  print *, 'Boosting calibration CV, prefit and frozen workflows: PASS'
end program
