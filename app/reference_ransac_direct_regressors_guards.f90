program reference_ransac_direct_regressors_guards
 use sklearn,only:dp,ransac_regressor,bayesian_ridge,ard_regression,huber_regressor, &
 tweedie_regressor,poisson_regressor,gamma_regressor,csr_from_dense,csc_from_csr,csc_matrix
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(ransac_regressor)::model
 type(bayesian_ridge)::bayes
 type(ard_regression)::ard
 type(huber_regressor)::huber
 type(tweedie_regressor)::tweedie
 type(poisson_regressor)::poisson
 type(gamma_regressor)::gamma
 type(csc_matrix)::query
 real(dp)::x(36,3),y(36),w(36)
 real(dp),allocatable::prediction(:,:)
 integer::kind,i,j
 character(32)::arg,mode
 call get_command_argument(1,arg);read(arg,*)kind;call get_command_argument(2,mode)
 do j=1,3
 do i=1,36;x(i,j)=sin(.31_dp*i*j);enddo
 enddo
 y=exp(.15_dp*x(:,1)-.1_dp*x(:,3))+1;w=1
 bayes%tol=1.e-8_dp;ard%tol=1.e-8_dp
 huber%tol=1.e-9_dp;huber%max_iter=300;huber%epsilon=1.5_dp;huber%alpha=.03_dp
 tweedie%power=1.5_dp;tweedie%link='log';tweedie%alpha=.03_dp;tweedie%tol=1.e-10_dp;tweedie%max_iter=400
 poisson%alpha=.03_dp;poisson%tol=1.e-10_dp;poisson%max_iter=400
 gamma%alpha=.03_dp;gamma%tol=1.e-10_dp;gamma%max_iter=400
 select case(kind)
 case(0);allocate(model%base_estimator,source=bayes)
 case(1);allocate(model%base_estimator,source=ard)
 case(2);allocate(model%base_estimator,source=huber)
 case(3);allocate(model%base_estimator,source=tweedie)
 case(4);allocate(model%base_estimator,source=poisson)
 case(5);allocate(model%base_estimator,source=gamma)
 end select
 if(mode/='missing_min')call model%set_min_samples(8)
 model%residual_threshold=10;model%max_trials=1
 select case(trim(mode))
 case('missing_min');call model%fit(x,y)
 case('sparse');call model%fit(csr_from_dense(x),y)
 case('ard_weight');call model%fit(x,y,w)
 case('query_width')
 call model%fit(x,y);prediction=model%predict_matrix(x(:,:2))
 case('query_nan_tail')
 call model%fit(x,y);query=csc_from_csr(csr_from_dense(x))
 query%data=[query%data,ieee_value(0._dp,ieee_quiet_nan)];query%indices=[query%indices,1]
 prediction=model%predict_matrix(query)
 end select
 print *,'unexpected direct RANSAC guard acceptance'
end program
