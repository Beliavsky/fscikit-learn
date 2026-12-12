program reference_iterative_search_driver
 use sklearn_common,only:dp
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_linear_model,only:ridge
 use sklearn_neighbors,only:kneighbors_regressor
 use sklearn_ensemble,only:extra_trees_regressor
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param,parameter_value,parameter_set
 use sklearn_search_adapters,only:set_search_params
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(iterative_imputer)::model
 type(ridge)::r
 type(kneighbors_regressor)::knn
 type(extra_trees_regressor)::forest
 type(grid_search_cv)::search
 real(dp)::x(18,4),q(6,4),y(18),marker
 real(dp),allocatable::z(:,:),a(:,:),b(:,:)
 character(220)::input(4)
 character(:),allocatable::names(:)
 integer::kind,base,variant,seed,i,j,unit
 character(1024)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)kind,base,variant,seed;close(unit)
 marker=ieee_value(0._dp,ieee_quiet_nan);if(variant==1)marker=-99
 do i=1,18
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  y(i)=x(i,2)
  if(mod(i,3)==0)x(i,1)=marker
  if(mod(i,4)==0)x(i,3)=marker
  if(variant==2)x(i,4)=marker
 end do
 q=x(:6,:)
 r%alpha=.3_dp;r%solver='lsqr';r%tol=1.e-12_dp;knn%n_neighbors=3
 forest%n_estimators=5;forest%max_depth=3;forest%random_state=seed
 select case(base)
 case(1);allocate(model%base_estimator,source=r)
 case(2);allocate(model%base_estimator,source=knn)
 case(3);allocate(model%base_estimator,source=forest)
 end select
 call apply('missing_values',param(marker));call apply('max_iter',param(2));call apply('tol',param(0._dp));call apply('random_state',param(seed))
 call apply('fill_value',param());call apply('n_nearest_features',param())
 call apply('min_value',param([-2._dp,-2._dp,-2._dp,-2._dp]));call apply('max_value',param([2._dp,2._dp,2._dp,2._dp]))
 if(variant==1)then
  call apply('initial_strategy',param('median'));call apply('imputation_order',param('descending'))
  call apply('n_nearest_features',param(2));call apply('add_indicator',param(.true.));call apply('skip_complete',param(.true.))
 else if(variant==2)then
  call apply('initial_strategy',param('constant'));call apply('fill_value',param(.25_dp))
  call apply('keep_empty_features',param(.true.));call apply('imputation_order',param('random'));call apply('n_nearest_features',param(1))
 else if(variant==3)then
  call apply('sample_posterior',param(.true.));call apply('add_indicator',param(.true.))
 else if(variant==4)then
  call apply('max_iter',param(0));call apply('min_value',param(-2._dp));call apply('max_value',param(2._dp))
 end if
 if(base==4)call apply('estimator__alpha_1',param(.01_dp))
 input=[repeat('a',220),repeat('b',220),repeat('c',220),repeat('d',220)]
 if(kind==1)then
  if(variant==5)then
   z=model%fit_transform(x,input);a=model%transform(q,input)
  else
   z=model%fit_transform(x);a=model%transform(q)
  end if
  b=model%transform(q);names=model%get_feature_names_out()
  write(*,'(*(es25.16e3,1x))')real(model%n_iter_,dp),real(model%n_features_with_missing_,dp),real(size(model%imputation_sequence_),dp),z,a,b
  do i=1,size(names)
   write(*,'(a)')'NAME '//trim(names(i))
  end do
 else
  search%cv=3;search%scorer_func=>copied_score;allocate(search%estimator,source=model)
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  select case(base)
  case(0)
   search%param_grid(1)%axes(1)%name='max_iter';search%param_grid(1)%axes(1)%values=[param(0),param(2)]
  case(1)
   search%param_grid(1)%axes(1)%name='estimator__alpha';search%param_grid(1)%axes(1)%values=[param(.1_dp),param(1._dp)]
  case(2)
   search%param_grid(1)%axes(1)%name='estimator__n_neighbors';search%param_grid(1)%axes(1)%values=[param(1),param(3)]
  case(3)
   search%param_grid(1)%axes(1)%name='estimator__n_estimators';search%param_grid(1)%axes(1)%values=[param(3),param(5)]
  case(4)
   search%param_grid(1)%axes(1)%name='estimator__alpha_1';search%param_grid(1)%axes(1)%values=[param(1.e-6_dp),param(.01_dp)]
  end select
  call search%fit(x,y)
  write(*,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score,search%cv_results_%std_test_score,real(search%cv_results_%rank_test_score,dp)
  write(*,'(*(es25.16e3,1x))')real(search%best_index_-1,dp),search%best_score_
  a=search%transform_mutable(q);b=search%transform_mutable(q)
  write(*,'(*(es25.16e3,1x))')a,b
 end if
contains
 subroutine apply(name,value)
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  type(parameter_set)::settings
  allocate(settings%items(1));settings%items(1)%name=name;settings%items(1)%value=value
  call set_search_params(model,settings)
 end subroutine
 real(dp)function copied_score(estimator,x,yr,yi)result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  type(iterative_imputer)::working
  real(dp),allocatable::mapped(:,:)
  select type(estimator)
  type is(iterative_imputer);working=estimator
  end select
  mapped=working%transform(x);value=-sum(mapped**2)/size(mapped)
 end function
end program
