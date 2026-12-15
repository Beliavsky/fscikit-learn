program test_density_metrics
 use sklearn_common,only:dp,require
 use sklearn_density,only:kernel_density
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params
 use sklearn_search,only:grid_search_cv
 use sklearn_feature_composition,only:clone_model
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan,ieee_negative_inf
 use,intrinsic::ieee_exceptions
 implicit none
 type(kernel_density)::model,empty
 type(parameter_set)::settings
 type(grid_search_cv)::search
 class(*),allocatable::fresh
 real(dp)::x(6,2),q(2,2),expected(2),h,pi,total,d
 real(dp),allocatable::scores(:),baseline(:),tree_bounds(:,:,:),radii(:),masses(:)
 integer,allocatable::tree_ids(:),tree_spans(:,:)
 integer::i,j
 logical::before(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all))
 character(32)::guard
 do i=1,6;x(i,:)=[real(i,dp)/3,real(i*i,dp)/20];end do
 q=x([2,5],:);h=.8_dp;pi=acos(-1._dp)
 model%metric='seuclidean';model%metric_params%v=[1._dp,4._dp];model%bandwidth=h;model%leaf_size=2
 call get_command_argument(1,guard)
 select case(trim(guard))
 case('kd_metric');model%algorithm='kd_tree';call model%fit(x);error stop 'KD metric accepted'
 case('variance_missing');deallocate(model%metric_params%v);call model%fit(x);error stop 'missing V accepted'
 case('variance_length');model%metric_params%v=[1._dp];call model%fit(x);error stop 'bad V accepted'
 case('callback_missing');model%metric='pyfunc';model%metric_params=neighbor_metric_parameters();call model%fit(x);error stop 'missing callback accepted'
 end select
 call model%fit(x);scores=model%score_samples(q)
 do i=1,2
  total=0
  do j=1,6
   d=(q(i,1)-x(j,1))**2+(q(i,2)-x(j,2))**2/4
   total=total+exp(-d/(2*h*h))
  end do
  expected(i)=log(total/(6*2*pi*h*h))
 end do
 call require(model%algorithm_=='ball_tree'.and.maxval(abs(scores-expected))<1.e-12_dp,'SEuclidean KDE matches analytic Gaussian sum')
 baseline=scores;model%metric_params%v=99;model%metric='invalid';scores=model%score_samples(q)
 call require(all(scores==baseline),'KDE fitted metric data remains owned after constructor changes')
 model=empty;model%metric='mahalanobis';allocate(model%metric_params%vi(2,2));model%metric_params%vi=0
 model%metric_params%vi(1,1)=1;model%metric_params%vi(2,2)=.25_dp;model%bandwidth=h;model%leaf_size=2
 call model%fit(x);scores=model%score_samples(q)
 call require(maxval(abs(scores-expected))<1.e-12_dp,'Mahalanobis KDE uses fitted precision')
 model=empty;model%metric='pyfunc';model%metric_params%func=>custom_distance
 call model%fit(x);scores=model%score_samples(q)
 call require(model%algorithm_=='ball_tree'.and.all(scores<0),'KDE callable metric chooses BallTree')
 call clone_model(model,fresh)
 select type(fresh)
 type is(kernel_density)
  call require(associated(fresh%metric_params%func).and..not.allocated(fresh%x_),'KDE clone preserves callback and clears fitted state')
 end select
 allocate(settings%items(1));settings%items(1)%name='bandwidth';settings%items(1)%value=param('scott')
 call set_search_params(model,settings);call require(model%bandwidth_rule=='scott','typed KDE bandwidth rule')
 settings%items(1)%value=param(.7_dp);call set_search_params(model,settings)
 call require(model%bandwidth_rule=='fixed'.and.model%bandwidth==.7_dp,'numeric KDE bandwidth resets string rule')
 model=empty;model%metric='minkowski';model%metric_params%p=ieee_value(0._dp,ieee_quiet_nan)
 call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,modes)
 call model%fit(x);scores=model%score_samples(q)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
 call require(all(ieee_is_nan(scores)),'typed Minkowski NaN p follows Source KDE score behavior')
 call require(all(before.eqv.after).and.all(modes.eqv.new_modes),'KDE typed NaN p preserves IEEE state')
 model%algorithm='ball_tree';call model%fit(x)
 call model%get_tree_arrays(tree_ids,tree_spans,tree_bounds,radii,masses)
 call require(all(ieee_is_nan(radii)),'Source BallTree converts zero reduced radius with NaN exponent')
 model=empty;model%metric='seuclidean';model%metric_params%v=[1._dp,4._dp]
 allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='bandwidth';search%param_grid(1)%axes(1)%values=[param(.7_dp),param(1.1_dp)]
 search%cv=3;call search%fit(x);scores=search%score_samples(q)
 call require(size(scores)==2.and.allocated(search%best_estimator_),'bare KDE search supports target-free fits')
 model=empty;model%metric='minkowski';model%p=ieee_value(0._dp,ieee_negative_inf)
 call model%fit(x);scores=model%score_samples(q)
 do i=1,2
  total=0
  do j=1,6
   d=maxval(abs(q(i,:)-x(j,:)));total=total+exp(-.5_dp*d*d)
  end do
  expected(i)=log(total/(6*2*pi))
 end do
 call require(maxval(abs(scores-expected))<1.e-12_dp,'legacy KDE negative-infinite p retains Chebyshev alias')
 model=empty;model%metric='minkowski';model%metric_params%p=ieee_value(0._dp,ieee_negative_inf)
 call model%fit(x);scores=model%score_samples(q)
 call require(maxval(abs(scores-expected))<1.e-12_dp,'typed KDE negative-infinite p follows direct DistanceMetric factory')
 model=empty;model%metric='hamming';call model%fit(x,spread(0._dp,1,6));scores=model%score_samples(q)
 call require(all(ieee_is_nan(scores)),'zero-weight generic BallTree centroids retain Source nonfinite result')
 print *,'KDE BallTree metrics, callable parameters, owned clones, typed controls and IEEE states: PASS'
contains
 function custom_distance(x,y)result(value)
  real(dp),intent(in)::x(:),y(:)
  real(dp)::value
  value=sqrt(sum((x-y)**2))+.125_dp*sum(abs(x-y))
 end function
end program
