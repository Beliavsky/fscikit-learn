program test_gp_kernel_parameters
 use sklearn_common,only:dp,require
 use sklearn_gp_kernels
 use sklearn_gaussian_process,only:gaussian_process_regressor
 use sklearn_parameter_space,only:parameter_value,parameter_set,param
 use sklearn_search_adapters,only:set_search_params
 use sklearn_search,only:grid_search_cv
 implicit none
 type(gp_kernel)::kernel,changed,expected,child,constant,powered
 type(parameter_value)::value
 type(parameter_set)::settings
 type(gaussian_process_regressor)::reg
 type(grid_search_cv)::search
 real(dp)::x(18,3),y(18),bounds(3,2),pair(1,2)
 real(dp),allocatable::a(:,:),b(:,:),matrix(:,:)
 integer::i
 character(32)::mode
 ! Preserve this fixture's optimizer configuration.
 reg%optimizer='none'
 do i=1,18
  x(i,:)=[sin(.7_dp*i),cos(.31_dp*i),sin(.23_dp*i)];y(i)=sin(x(i,1))+.3_dp*x(i,2)
 enddo
 bounds(:,1)=[.1_dp,.2_dp,.3_dp];bounds(:,2)=[1._dp,2._dp,3._dp];pair(1,:)=[.2_dp,2._dp]
 kernel=constant_covariance(1.2_dp)*rbf_covariance([.4_dp,.7_dp,.9_dp])+white_covariance(.03_dp)
 call get_command_argument(1,mode)
 select case(mode)
 case('wrong_columns');changed=kernel%with_parameter_bounds('k2__noise_level_bounds',bounds(:,:1));error stop 'one bound column accepted'
 case('wrong_rows');changed=kernel%with_parameter_bounds('k1__k2__length_scale_bounds',bounds(:2,:));error stop 'bad ARD rows accepted'
 case('reversed');pair(1,:)=[2._dp,.2_dp];changed=kernel%with_parameter_bounds('k2__noise_level_bounds',pair);error stop 'reversed bounds accepted'
 case('child_leaf');changed=kernel%with_child('k2__k1',rbf_covariance());error stop 'leaf child accepted'
 case('bounds_name');changed=kernel%with_parameter_bounds('k1__k2__nu_bounds',pair);error stop 'unknown bounds accepted'
 case('matrix_type');value=param(1._dp);matrix=value%as_real_matrix();error stop 'scalar as matrix accepted'
 end select
 changed=kernel%with_parameter_bounds('k1__k1__constant_value_bounds',pair)
 changed=changed%with_parameter_bounds('k1__k2__length_scale_bounds',bounds)
 call require(changed%n_dims()==5,'named active bound dimension')
 call require(maxval(abs(changed%matrix(x)-kernel%matrix(x)))==0,'bounds preserve covariance values')
 changed=changed%with_parameter_bounds('k1__k2__length_scale_bounds',reshape([real(dp)::],[0,2]),fixed=.true.)
 call require(changed%n_dims()==2.and.size(changed%gradient(x),3)==2,'fixed ARD bounds remove gradient channels')
 changed=changed%with_parameter_bounds('k1__k2__length_scale_bounds',bounds)
 constant=constant_covariance(1.2_dp);constant=constant%with_bounds(log(pair))
 child=matern_covariance([.5_dp,.8_dp,1.1_dp],2.5_dp);child=child%with_bounds(log(bounds))
 expected=constant*child+white_covariance(.03_dp)
 changed=changed%with_child('k1__k2',child)
 call require(all(changed%bounds()==expected%bounds()).and.all(changed%theta()==expected%theta()),'child replacement preserves sibling bounds')
 call require(all(changed%matrix(x)==expected%matrix(x)).and.all(changed%gradient(x)==expected%gradient(x)), &
  'child replacement covariance and gradient')
 powered=kernel**2;changed=powered%with_child('kernel__k1',child)
 expected=(child+white_covariance(.03_dp))**2
 call require(all(changed%matrix(x)==expected%matrix(x)),'power kernel child replacement')
 value=param(bounds);bounds=2*bounds;matrix=value%as_real_matrix()
 call require(all(2*matrix==bounds),'matrix-valued parameters own their data')
 value=param(reshape([1,2,3,4],[2,2]));matrix=value%as_real_matrix()
 call require(all(matrix==reshape([1._dp,2._dp,3._dp,4._dp],[2,2])),'integer matrix parameter conversion')
 allocate(settings%items(2));settings%items(1)%name='kernel__k2__length_scale_bounds';settings%items(1)%value=param(bounds)
 settings%items(2)%name='kernel__k2';settings%items(2)%value=param(child)
 reg%kernel=constant*rbf_covariance([.4_dp,.7_dp,.9_dp]);call set_search_params(reg,settings)
 call require(reg%kernel%n_dims()==4,'replacement child precedes deeper bounds update')
 reg%kernel=rbf_covariance([.4_dp,.7_dp,.9_dp]);reg%kernel=reg%kernel%with_bounds(log(bounds))
 settings%items(1)%name='kernel__length_scale_bounds';settings%items(1)%value=param([.2_dp,2._dp])
 settings%items(2)%name='kernel__length_scale';settings%items(2)%value=param(.8_dp)
 call set_search_params(reg,settings)
 call require(reg%kernel%n_dims()==1.and.all(shape(reg%kernel%bounds())==[1,2]),'paired ARD resize and bounds are atomic')
 reg%kernel=constant*rbf_covariance([.4_dp,.7_dp,.9_dp])
 allocate(search%estimator,source=reg);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
 search%param_grid(1)%axes(1)%name='kernel__k2';search%param_grid(1)%axes(1)%values=[param(child),param(rbf_covariance([.5_dp,.8_dp,1.1_dp]))]
 search%param_grid(1)%axes(2)%name='kernel__k2__length_scale_bounds';search%param_grid(1)%axes(2)%values=[param(bounds),param(.5_dp*bounds)]
 search%cv=3;search%scoring='neg_mean_squared_error';call search%fit(x,y)
 call require(size(search%cv_results_%params)==4.and.search%best_index_>0,'matrix bounds and child-kernel parameter grid')
 value=search%best_params_%get('kernel__k2__length_scale_bounds');matrix=value%as_real_matrix()
 call require(all(matrix==bounds),'fitted grid retains owned matrix parameter values')
 reg%kernel=constant*rbf_covariance([.4_dp,.7_dp,.9_dp])+white_covariance(.03_dp)
 settings%items(1)%name='kernel__k1';settings%items(1)%value=param(rbf_covariance(.9_dp))
 settings%items(2)%name='kernel__k1__k2__length_scale';settings%items(2)%value=param(.4_dp)
 call set_search_params(reg,settings);expected=rbf_covariance(.9_dp)+white_covariance(.03_dp)
 call require(all(reg%kernel%matrix(x)==expected%matrix(x)),'Source direct-child snapshot keeps detached updates detached')
 reg%kernel=constant*rbf_covariance([.4_dp,.7_dp,.9_dp])+white_covariance(.03_dp)
 settings%items(1)%name='kernel__k1__k2__length_scale';settings%items(1)%value=param(.4_dp)
 settings%items(2)%name='kernel__k1__k2';settings%items(2)%value=param(matern_covariance(1.2_dp,2.5_dp))
 call set_search_params(reg,settings);expected=constant*matern_covariance(1.2_dp,2.5_dp)+white_covariance(.03_dp)
 call require(all(reg%kernel%matrix(x)==expected%matrix(x)),'Source deep child updates preserve original batch order')
 print *,'GP kernel structure and named bounds: PASS'
end program
