program test_imputer_composed_bases
 use sklearn,only:dp,iterative_imputer,pipeline,standard_scaler,bayesian_ridge
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 type(iterative_imputer)::model
 type(pipeline)::base
 type(standard_scaler)::scaler
 type(bayesian_ridge)::reg
 real(dp)::x(18,4)
 real(dp),allocatable::z(:,:),q(:,:)
 integer::i,j
 do j=1,4
 do i=1,18
 x(i,j)=sin(.17_dp*i*j)+.03_dp*j
 enddo
 enddo
 x(3,1)=-99;x(6,3)=-99
 allocate(base%steps(2));base%steps(1)%name='scale';allocate(base%steps(1)%model,source=scaler)
 base%steps(2)%name='reg';allocate(base%steps(2)%model,source=reg)
 allocate(model%base_estimator,source=base)
 model%missing_is_nan=.false.;model%missing_values=-99;model%max_iter=2;model%sample_posterior=.true.
 z=model%fit_transform(x);q=model%transform(x)
 call require(all(ieee_is_finite(z)).and.all(ieee_is_finite(q)),'composed posterior imputation must be finite')
 call require(all(pack(z,x/=-99)==pack(x,x/=-99)),'imputation changed observed entries')
 select type(fitted=>model%imputation_sequence_(1)%base_estimator)
 type is(pipeline)
  call require(fitted%is_fitted(),'imputation sequence lost fitted Pipeline')
 class default
  error stop 'imputation sequence lost its estimator type'
 end select
 print *,'composed imputer estimator smoke passed'
end program
