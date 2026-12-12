program test_iterative_search
 use sklearn_common,only:dp,require
 use sklearn_iterative_impute,only:iterative_imputer,clone_iterative_parameters
 use sklearn_impute_search,only:set_imputer_parameter
 use sklearn_search_adapters,only:reset_search_clone,set_search_params,fit_search_native
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_linear_model,only:ridge
 use sklearn_neighbors,only:kneighbors_regressor
 implicit none
 type(iterative_imputer)::model,copy,fresh
 type(ridge)::r
 type(kneighbors_regressor)::knn
 type(parameter_set)::settings
 real(dp)::x(12,3)
 real(dp),allocatable::z(:,:),a(:,:),b(:,:)
 character(220)::input(3),bad(3)
 character(:),allocatable::names(:)
 character(24)::arg
 logical::handled
 integer::i
 call get_command_argument(1,arg)
 do i=1,12
  x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(i,dp)/12]
  if(mod(i,3)==0)x(i,1)=-99
 end do
 model%missing_is_nan=.false.;model%missing_values=-99;model%max_iter=2;model%random_state=42
 model%sample_posterior=.true.;model%add_indicator=.true.
 input=[repeat('a',220),repeat('b',220),repeat('c',220)];bad=input;bad(1)='wrong'
 z=model%fit_transform(x,input);names=model%get_feature_names_out()
 call require(len_trim(names(1))==220.and.len_trim(names(4))==237,'iterative names have no fixed 128-character truncation')
 if(arg=='wrong_names')then
  names=model%get_feature_names_out(bad);error stop 'wrong learned names accepted'
 else if(arg=='name_count')then
  a=model%transform(x,input(:2));error stop 'wrong transform names accepted'
 else if(arg=='zero_neighbors')then
  call set_imputer_parameter(model,'n_nearest_features',param(0),handled);error stop 'zero neighbors accepted as None'
 else if(arg=='long_order')then
  call set_imputer_parameter(model,'imputation_order',param('ascending_extra_suffix'),handled);error stop 'truncated order accepted'
 else if(arg=='weights')then
  call fit_search_native(model,x,sample_weight=spread(1._dp,1,12));error stop 'fit weights accepted'
 end if
 copy=clone_iterative_parameters(model)
 call require(.not.allocated(copy%imputation_sequence_).and..not.allocated(copy%feature_names_in_),'iterative constructor clone clears learned state')
 fresh=copy;a=copy%fit_transform(x);b=fresh%fit_transform(x)
 call require(all(a==b),'cloned imputer starts fresh integer-seeded RNG')
 call reset_search_clone(model)
 call require(model%n_features_in_==0.and..not.allocated(model%initial_statistics_),'search clone clears fitted imputer statistics')
 call model%fit(x);names=model%get_feature_names_out();call require(trim(names(1))=='x0','unnamed refit resets learned names')
 call set_imputer_parameter(model,'min_value',param([-2._dp,-2._dp,-2._dp]),handled)
 call set_imputer_parameter(model,'min_value',param(-3._dp),handled)
 call require(.not.allocated(model%min_values).and.model%min_value==-3,'scalar bound replaces array bound')
 call set_imputer_parameter(model,'n_nearest_features',param(),handled)
 call require(model%n_nearest_features==0,'None nearest-feature routing')
 allocate(model%base_estimator,source=r);allocate(settings%items(1));settings%items(1)%name='estimator__alpha';settings%items(1)%value=param(.25_dp)
 call set_search_params(model,settings)
 select type(base=>model%base_estimator)
 type is(ridge);call require(base%alpha==.25_dp,'nested custom estimator parameter')
 end select
 call set_imputer_parameter(model,'estimator',param(),handled)
 call require(.not.allocated(model%base_estimator),'None restores Bayesian default')
 call r%fit(x(:,2:3),x(:,2));allocate(model%base_estimator,source=r)
 copy=clone_iterative_parameters(model)
 select type(base=>copy%base_estimator)
 type is(ridge)
  call require(base%n_features_in_==0.and..not.allocated(base%coef_),'nested Ridge constructor drops fitted coefficients')
 end select
 deallocate(model%base_estimator);call knn%fit(x(:,2:3),x(:,2));allocate(model%base_estimator,source=knn)
 call reset_search_clone(model)
 select type(base=>model%base_estimator)
 type is(kneighbors_regressor)
  call require(base%n_features_in_==0.and..not.allocated(base%y_),'nested KNN constructor drops training rows')
 end select
 print *,'iterative typed controls, clone RNG reset and learned feature names passed'
end program
