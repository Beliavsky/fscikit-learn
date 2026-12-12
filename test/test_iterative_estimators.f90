program test_iterative_estimators
 use sklearn_common,only:dp,require
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_linear_model,only:elastic_net,ridge
 use sklearn_ensemble,only:extra_trees_regressor
 use sklearn_dummy,only:dummy_regressor,dummy_classifier
 implicit none
 type(iterative_imputer)::model,fresh,copy
 type(elastic_net)::base,clean
 type(ridge)::r
 type(extra_trees_regressor)::trees
 type(dummy_regressor)::dummy
 type(dummy_classifier)::classifier
 real(dp)::x(16,4),q(4,4),oldx(10,2),oldy(10)
 real(dp),allocatable::z(:,:),want(:,:),again(:,:),before(:),after(:)
 integer::i,j
 character(24)::arg
 call get_command_argument(1,arg)
 do i=1,16
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
 end do
 q=x(:4,:);oldx=x(:10,2:3);where(oldx==-99)oldx=0
 oldy=x(:10,2)
 model%missing_is_nan=.false.;model%missing_values=-99;model%max_iter=3;model%tol=0
 if(arg=='classifier')then
  allocate(model%base_estimator,source=classifier);z=model%fit_transform(x);error stop 'classifier base accepted'
 else if(arg=='posterior_ridge')then
  allocate(model%base_estimator,source=r);model%sample_posterior=.true.;z=model%fit_transform(x);error stop 'Ridge posterior accepted'
 end if
 base%alpha=.02_dp;base%l1_ratio=.3_dp;base%tol=1.e-10_dp;base%max_iter=5000;base%warm_start=.true.
 clean=base;call base%fit(oldx,oldy);before=base%predict(oldx)
 allocate(model%base_estimator,source=base);fresh=model
 deallocate(fresh%base_estimator);allocate(fresh%base_estimator,source=clean)
 z=model%fit_transform(x);want=fresh%fit_transform(x)
 call require(maxval(abs(z-want))<1.e-13_dp,'IterativeImputer clones warm-start prototype before each fit')
 select type(prototype=>model%base_estimator)
 type is(elastic_net)
  after=prototype%predict(oldx);call require(all(before==after),'fitted prototype remains unchanged')
 end select
 call require(all([(allocated(model%imputation_sequence_(i)%base_estimator),i=1,size(model%imputation_sequence_))]),'sequence owns custom fitted regressors')
 copy=model;again=copy%transform(q);want=model%transform(q)
 call require(all(again==want),'copied custom sequence replays independently')
 deallocate(model%base_estimator);dummy%strategy='mean';allocate(model%base_estimator,source=dummy)
 model%sample_posterior=.true.;z=model%fit_transform(x);want=model%transform(q);again=model%transform(q)
 call require(all(want==again),'DummyRegressor posterior zero uncertainty consumes no draws')
 trees%n_estimators=3;trees%max_depth=3;trees%random_state=42;trees%warm_start=.true.
 call trees%fit(oldx,oldy);deallocate(model%base_estimator);allocate(model%base_estimator,source=trees)
 model%sample_posterior=.false.;z=model%fit_transform(x)
 select type(prototype=>model%base_estimator)
 class is(extra_trees_regressor)
  call require(prototype%n_features_in_==2,'forest prototype fitted width is unchanged')
 end select
 print *,'custom iterative estimators, warm-start cloning and sequence replay passed'
end program
