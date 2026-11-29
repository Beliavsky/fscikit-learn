program test_multioutput_boosting
  use sklearn_common, only: dp,require
  use sklearn_multioutput
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_regressor,hist_gradient_boosting_classifier
  use sklearn_classic_gradient_boosting, only: gradient_boosting_regressor,gradient_boosting_classifier
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan
  implicit none
  type(multi_output_regressor) :: reg
  type(multi_output_classifier) :: clf
  type(regressor_chain) :: rchain
  type(classifier_chain) :: cchain
  type(hist_gradient_boosting_regressor) :: hr
  type(hist_gradient_boosting_classifier) :: hc
  type(gradient_boosting_regressor) :: gr
  type(gradient_boosting_classifier) :: gc
  type(multioutput_probability), allocatable :: probs(:)
  real(dp) :: x(48,3),missing(48,3),y(48,2),w(48)
  real(dp), allocatable :: prediction(:,:),response(:,:)
  integer :: cy(48,2),i,j
  integer, allocatable :: labels(:,:)
  do i=1,48
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,3),dp)]
  end do
  y(:,1)=2*x(:,1)-x(:,2);y(:,2)=x(:,1)+2*x(:,2)
  cy(:,1)=0;cy(:,2)=merge(1,0,x(:,1)>0)
  missing=x;missing(2,1)=ieee_value(0._dp,ieee_quiet_nan);w=1;w(1)=0
  hr%max_iter=8;hr%min_samples_leaf=3;hr%max_bins=16;hr%categorical_indices=[3];hr%warm_start=.true.
  call hr%fit(x,y(:,1),w);hr%max_iter=4
  call reg%fit(missing,y,hr,w);prediction=reg%predict(missing)
  call require(all(shape(prediction)==[48,2]).and.hr%n_iter_==8,'hist independent regression and template preservation')
  do j=1,2
    select type(child=>reg%estimators_(j)%estimator_)
    type is(hist_gradient_boosting_regressor)
      call require(child%n_iter_==4,'fresh independent histogram heads')
      call require(all(child%categorical_indices==[3]),'retained categorical constructor indices')
    end select
  end do
  hc%max_iter=4;hc%min_samples_leaf=3;hc%categorical_indices=[3]
  call clf%fit(missing,cy,hc);probs=clf%predict_proba(missing)
  call require(size(probs(1)%classes)==1.and.size(probs(1)%values,2)==2,'one-class histogram probability shape')
  labels=clf%predict(missing);call require(all(labels(:,1)==0),'independent one-class labels')
  rchain%order=[2,1];rchain%cv=2
  call rchain%fit(x,y,hr,w);prediction=rchain%predict(x)
  call require(all(shape(prediction)==[48,2]),'hist regression chain and CV')
  cchain%chain_method='predict_proba';cchain%cv=2
  call cchain%fit(x,cy,hc);response=cchain%predict_proba(x)
  call require(all(response(:,1)>.99_dp),'one-class chain response selects its actual class column')
  response=cchain%decision_function(x)
  call require(all(response(:,1)>30),'one-class chain decision sign follows source response helper')
  gr%n_estimators=8;gr%warm_start=.true.;gr%max_depth=2
  call gr%fit(x,y(:,1),w);gr%n_estimators=4
  call reg%fit(x,y,gr,w);call rchain%fit(x,y,gr,w)
  call require(gr%n_estimators_==8,'classic regression template remains fitted')
  gc%n_estimators=8;gc%warm_start=.true.;gc%max_depth=2
  cy(:,1)=1-cy(:,2)
  call gc%fit(x,cy(:,1),w);gc%n_estimators=4
  call clf%fit(x,cy,gc,w);probs=clf%predict_proba(x)
  cchain%chain_method='decision_function';call cchain%fit(x,cy,gc,w)
  response=cchain%decision_function(x)
  call require(gc%n_estimators_==8.and.size(response,2)==2,'classic classification wrappers')
  print *, 'Boosting independent multioutput models and chains: PASS'
end program
