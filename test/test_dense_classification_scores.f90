program test_dense_classification_scores
 use sklearn_common,only:dp,require
 use sklearn_univariate_selection
 use sklearn_feature_selection,only:select_k_best
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(select_k_best)::model
 real(dp)::x(6,2),zero(3,1),huge_x(6,2)
 real(dp),allocatable::s(:),p(:),z(:,:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 x(:,1)=[0._dp,1._dp,0._dp,9._dp,10._dp,9._dp];x(:,2)=[1._dp,2._dp,3._dp,1._dp,2._dp,3._dp]
 model=select_k_best(1)
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 call univariate_classification_scores(x,[0,0,0,1,1,1],s,p)
 call require(abs(s(1)-364.5_dp)<1.e-9_dp.and.s(2)==0.and.p(2)==1,'dense ANOVA group statistics')
 z=model%fit_transform(x,[0,0,0,1,1,1]);call require(size(z,2)==1,'dense selector inherits new scores')
 call univariate_classification_scores(x,[0,0,1,1,2,2],s,p,'chi2')
 call require(all(s>=0).and.all(p>=0).and.all(p<=1),'dense multiclass chi2 tails')
 zero=0;call univariate_classification_scores(zero,[0,1,2],s,p)
 call require(ieee_is_nan(s(1)).and.ieee_is_nan(p(1)),'zero residual ANOVA preserves undefined statistics')
 call univariate_classification_scores(zero,[0,0,0],s,p,'chi2')
 call require(ieee_is_nan(s(1)).and.ieee_is_nan(p(1)),'one-class chi2 two-head expansion')
 huge_x=x*1.e200_dp;call univariate_classification_scores(huge_x,[0,0,0,1,1,1],s,p)
 call require(any(ieee_is_nan(s)),'overflow produces quiet source-style scores')
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(h0.eqv.h1),'dense classification restores halting modes')
 ! Multiplication constructing huge_x may set inexact; isolate kernel state.
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.);call ieee_get_flag(ieee_all,f0)
 call univariate_classification_scores(huge_x,[0,0,0,1,1,1],s,p)
 call ieee_get_flag(ieee_all,f1);call require(all(f0.eqv.f1),'dense classification restores exception flags')
 call ieee_set_status(status)
 print *,'Dense classification grouping, priors, selectors, degeneracy and IEEE: PASS'
end program
