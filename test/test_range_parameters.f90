program test_range_parameters
 use sklearn,only:dp,parameter_value,parameter_set,parameter_grid,param,sample_parameters, &
  minmax_scaler,robust_scaler,elastic_net,pipeline,grid_search_cv
 use sklearn_search_adapters,only:set_search_params
 use sklearn_common,only:require
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
 implicit none
 type(parameter_value)::value,copied
 type(parameter_set)::parameters
 type(parameter_grid)::grid,distribution(1)
 type(parameter_set),allocatable::candidates(:),sampled(:)
 type(minmax_scaler)::minimum
 type(robust_scaler)::robust
 type(elastic_net)::base
 type(pipeline)::flow
 type(grid_search_cv)::search,owned
 real(dp)::bounds(2),special(3),x(24,2),y(24,2),weights(24)
 real(dp),allocatable::returned(:),prediction(:,:)
 integer::i
 character(24)::mode
 call get_command_argument(1,mode)
 allocate(parameters%items(1));parameters%items(1)%name='feature_range'
 select case(trim(mode))
 case('kind')
  parameters%items(1)%value=param(.3_dp);call set_search_params(minimum,parameters)
  error stop 'scalar range was accepted'
 case('unallocated')
  parameters%items(1)%value%kind=6;call set_search_params(minimum,parameters)
  error stop 'unallocated range was accepted'
 case('feature_length')
  parameters%items(1)%value=param([0._dp,1._dp,2._dp]);call set_search_params(minimum,parameters)
  error stop 'three-value feature range was accepted'
 case('quantile_length')
  parameters%items(1)%name='quantile_range';parameters%items(1)%value=param([25._dp])
  call set_search_params(robust,parameters);error stop 'one-value quantile range was accepted'
 end select
 bounds=[-1._dp,2._dp];value=param(bounds);bounds=99
 returned=value%as_real_vector();call require(all(returned==[-1._dp,2._dp]),'constructor owns numeric vector')
 returned=17;returned=value%as_real_vector()
 call require(all(returned==[-1._dp,2._dp]),'vector accessor returns an owned copy')
 copied=value;copied%vector=33
 call require(all(value%vector==[-1._dp,2._dp]),'copied parameter owns its vector')
 special=[-0._dp,ieee_value(0._dp,ieee_quiet_nan),ieee_value(0._dp,ieee_positive_inf)]
 value=param(special);returned=value%as_real_vector()
 call require(all(transfer(returned,[0_int64],3)==transfer(special,[0_int64],3)),'special values round trip bitwise')
 value=param([-2,3]);returned=value%as_real_vector()
 call require(all(returned==[-2._dp,3._dp]),'integer vectors promote to real64')
 value=param([real(dp)::]);returned=value%as_real_vector()
 call require(size(returned)==0,'empty numeric vector is a value, not an empty axis')
 value=param();call require(.not.allocated(value%vector),'scalar assignment releases prior vector storage')
 allocate(grid%axes(2));grid%axes(1)%name='feature_range'
 grid%axes(1)%values=[param([0._dp,1._dp]),param([-1,2])]
 grid%axes(2)%name='alpha';grid%axes(2)%values=[param(.01_dp),param(.07_dp)]
 candidates=grid%enumerate();call require(size(candidates)==4,'vector candidates remain atomic grid values')
 value=candidates(2)%get('feature_range');returned=value%as_real_vector()
 call require(all(returned==[-1._dp,2._dp]),'sorted Cartesian enumeration retains vector components')
 sampled=sample_parameters([grid],4,17)
 sampled(1)%items(2)%value%vector=88
 value=candidates(1)%get('feature_range');returned=value%as_real_vector()
 call require(all(returned==[0._dp,1._dp]),'sampling owns vectors independently of enumerated grid')
 allocate(distribution(1)%axes(1));distribution(1)%axes(1)%name='range'
 distribution(1)%axes(1)%rvs=>draw_range;sampled=sample_parameters(distribution,5,17)
 do i=1,5
  value=sampled(i)%get('range');returned=value%as_real_vector()
  call require(size(returned)==2.and.returned(1)<returned(2),'distribution callback returns owned vector values')
 end do
 do i=1,24
  x(i,:)=[real(i,dp)/10,sin(real(i,dp))]
 end do
 y(:,1)=1+2*x(:,1)-x(:,2);y(:,2)=7+x(:,1)+x(:,2);weights=1;weights(1:2)=0
 base%alpha=.03_dp;base%l1_ratio=.4_dp;base%max_iter=2000;base%tol=1.e-10_dp
 allocate(flow%steps(2));flow%steps(1)%name='scale';allocate(flow%steps(1)%model,source=minimum)
 flow%steps(2)%name='model';allocate(flow%steps(2)%model,source=base)
 call flow%fit(x,y,weights);prediction=flow%predict_matrix(x)
 allocate(search%estimator,source=flow);allocate(search%param_grid(1));search%param_grid(1)=grid
 search%param_grid(1)%axes(1)%name='scale__feature_range';search%param_grid(1)%axes(2)%name='model__alpha'
 search%cv=3;search%scoring='neg_mean_squared_error';call search%fit(x,y,weights)
 call require(all(prediction==flow%predict_matrix(x)),'range search preserves fitted caller Pipeline')
 prediction=search%predict_matrix(x);owned=search
 search%cv_results_%params(1)%items(2)%value%vector=99
 call require(all(prediction==owned%predict_matrix(x)),'copied search owns parameter vectors and selected estimator')
 print *,'range parameter tests passed'
contains
 function draw_range(rng)result(result)
  type(legacy_random_state),intent(inout)::rng
  type(parameter_value)::result
  real(dp)::lower
  lower=rng%uniform();result=param([lower,lower+1])
 end function
end program
