program test_factor_noise
 use sklearn_common,only:dp,require
 use sklearn_factor_analysis,only:factor_analysis
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 use,intrinsic::ieee_exceptions
 implicit none
 type(factor_analysis)::model
 real(dp)::x(12,3)
 integer::i,j,method,kind
 logical::before(size(ieee_all)),after(size(ieee_all))
 do j=1,3
  do i=1,12
   x(i,j)=sin(.31_dp*i*j)+cos(.13_dp*i)+.2_dp*j
  end do
 end do
 do method=0,1
  do kind=0,1
   model=factor_analysis();model%n_components=1;model%max_iter=2
   if(method==1)model%svd_method='randomized'
   model%noise_variance_init=[0._dp,real(kind,dp),2._dp*kind]
   call ieee_get_flag(ieee_all,before);call model%fit(x);call ieee_get_flag(ieee_all,after)
   call require(all(before.eqv.after),'zero-noise fit preserves IEEE flags')
   call require(model%n_iter_==2.and.model%converged_,'zero initial noise stops after finite second likelihood')
   call require(.not.ieee_is_finite(model%loglike_(1)).and.model%loglike_(1)>0,'zero initial noise retains positive infinite likelihood')
   call require(ieee_is_finite(model%loglike_(2)),'zero initial noise produces finite second likelihood')
   call require(all(model%noise_variance_>=1.e-12_dp),'zero initial noise uses Source floor')
  end do
 end do
 print *,'FactorAnalysis zero and partially zero noise initialization: PASS'
end program
