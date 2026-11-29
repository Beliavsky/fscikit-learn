program test_multiclass_boosting
  use sklearn_common, only: dp,require
  use sklearn_multiclass
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_classifier,hist_gradient_boosting_regressor
  use sklearn_classic_gradient_boosting, only: gradient_boosting_classifier,gradient_boosting_regressor
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan
  implicit none
  type(one_vs_rest_classifier) :: ovr
  type(one_vs_one_classifier) :: ovo
  type(output_code_classifier) :: code
  type(hist_gradient_boosting_classifier) :: hist
  type(hist_gradient_boosting_regressor) :: hist_reg
  type(gradient_boosting_classifier) :: classic
  type(gradient_boosting_regressor) :: classic_reg
  real(dp) :: x(48,3),weights(48),missing(48,3)
  real(dp), allocatable :: response(:,:)
  integer :: y(48),i,j
  integer, allocatable :: labels(:)
  do i=1,48
    x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(mod(i,3),dp)]
    y(i)=merge(-7,merge(4,19,x(i,1)<.5_dp),x(i,1)<-.5_dp)
  end do
  weights=1;weights(1)=0;missing=x;missing(2,1)=ieee_value(0._dp,ieee_quiet_nan)
  hist%max_iter=8;hist%min_samples_leaf=3;hist%max_bins=16;hist%warm_start=.true.
  hist%categorical_indices=[3]
  call hist%fit(missing,y,weights);hist%max_iter=4
  call ovr%fit(missing,y,hist)
  response=ovr%predict_proba(missing)
  call require(maxval(abs(sum(response,dim=2)-1))<1.e-14_dp,'hist OVR normalized probabilities')
  do j=1,size(ovr%estimators_)
    select type(child=>ovr%estimators_(j)%estimator_)
    type is(hist_gradient_boosting_classifier)
      call require(child%n_iter_==4,'hist multiclass heads are constructor clones')
      call require(all(child%categorical_indices==[3]),'hist head retains categorical constructor control')
    end select
  end do
  call require(hist%n_iter_==8,'hist caller template remains fitted at eight iterations')
  call ovo%fit(missing,y,hist,weights);labels=ovo%predict(missing)
  call require(size(labels)==48,'hist OVO supports missing numeric features')
  call code%fit(missing,y,hist);labels=code%predict(missing)
  call require(size(code%estimators_)==4,'hist ECOC binary heads')
  hist_reg%max_iter=4;hist_reg%min_samples_leaf=3
  call ovr%fit(missing,y,hist_reg,weights);labels=ovr%predict(missing)
  call ovo%fit(missing,y,hist_reg);response=ovo%decision_function(missing)
  call require(size(response,2)==3,'hist regressor OVO confidence aggregation')
  classic%n_estimators=8;classic%warm_start=.true.;classic%max_depth=2
  call classic%fit(x,y,weights);classic%n_estimators=4
  call ovr%fit(x,y,classic);response=ovr%decision_function(x)
  call require(size(response,2)==3.and.classic%n_estimators_==8,'classic OVR and caller preservation')
  call ovo%fit(x,y,classic,weights);call code%fit(x,y,classic,weights)
  labels=code%predict(x)
  classic_reg%n_estimators=4;classic_reg%max_depth=2
  call ovr%fit(x,y,classic_reg);call ovo%fit(x,y,classic_reg,weights)
  labels=ovo%predict(x)
  ! With a constant target the child is replaced, so even a finite-only
  ! classic template must not reject otherwise unused feature values.
  call ovr%fit(missing,0*y+4,classic);labels=ovr%predict(missing)
  call require(all(labels==4).and.ovr%estimators_(1)%constant_,'constant heads delegate no child validation')
  print *, 'Boosting multiclass reductions: PASS'
end program
