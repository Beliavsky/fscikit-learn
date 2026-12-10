program test_ridge_cv_registry
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use sklearn_named_metrics,only:get_scorer_names,is_regression_scorer,named_regression_score
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  implicit none
  type(ridge_cv)::model
  character(64),allocatable::names(:)
  real(dp)::x(8,2),y(8),w(8),expected
  integer::i,j,k,count
  names=get_scorer_names();count=0
  do i=1,8
    x(i,:)=[real(i,dp)/3,sin(real(i,dp))];y(i)=10+.1_dp*x(i,1)+.03_dp*cos(real(i,dp));w(i)=real(i,dp)/4
  enddo
  model%store_cv_results=.true.
  do k=1,size(names)
    if(.not.is_regression_scorer(names(k)))cycle
    count=count+1;model%scoring=names(k)
    if(names(k)=='neg_max_error')then
      call model%fit(x,y)
    else
      call model%fit(x,y,w)
    endif
    do j=1,size(model%alphas)
      if(names(k)=='neg_max_error')then
        expected=named_regression_score(names(k),y,model%cv_results_(:,j))
      else
        expected=named_regression_score(names(k),y,model%cv_results_(:,j),w)
      endif
      call require(abs(expected-model%cv_scores_(j))<1.e-13_dp*(1+abs(expected)),'shared regression registry score')
    enddo
  enddo
  call require(count==13,'all native named regression metrics supported')
  model%store_cv_results=.false.;model%cv=2;model%scoring='neg_mean_gamma_deviance'
  call model%fit(x,-y)
  call require(ieee_is_nan(model%best_score_).and.model%alpha_==model%alphas(1),'metric-domain failures retain NaN CV scores')
  print *,'RidgeCV complete native regression registry and metric-domain fold failures native passed'
end program
