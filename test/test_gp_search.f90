program test_gp_search
 use sklearn_common,only:dp,require
 use sklearn_gp_kernels
 use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
 use sklearn_parameter_space,only:parameter_value,parameter_set,param
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 use sklearn_search_adapters,only:set_search_params
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 implicit none
 type(gp_kernel)::kernel,changed,expected,stored
 type(parameter_value)::value
 type(parameter_set)::settings
 type(gaussian_process_regressor)::reg
 type(gaussian_process_classifier)::clf
 type(grid_search_cv)::search
 type(randomized_search_cv)::sampled
 type(pipeline)::pipe
 type(standard_scaler)::scale
 real(dp)::x(24,3),y(24)
 real(dp),allocatable::p(:,:),actual(:,:),wanted(:,:)
 integer::labels(24),i
 character(32)::mode
 ! Preserve this fixture's optimizer configuration.
 clf%optimizer='none'
 reg%optimizer='none'
 do i=1,24
  x(i,:)=[sin(.7_dp*i),cos(.31_dp*i),sin(.23_dp*i)]
  y(i)=sin(x(i,1))+.3_dp*x(i,2);labels(i)=merge(-7,11,mod(i,2)==0)
 enddo
 call get_command_argument(1,mode)
 allocate(settings%items(1));settings%items(1)%name='kernel__length_scale';settings%items(1)%value=param(.4_dp)
 select case(mode)
 case('missing_kernel');call set_search_params(reg,settings);error stop 'missing kernel accepted'
 case('wrong_kernel');settings%items(1)%name='kernel';settings%items(1)%value=param('rbf');call set_search_params(reg,settings);error stop 'kernel text accepted'
 case('wrong_child');reg%kernel=rbf_covariance();settings%items(1)%name='kernel__k1__length_scale';call set_search_params(reg,settings);error stop 'bad child accepted'
 case('unknown_parameter');reg%kernel=rbf_covariance();settings%items(1)%name='kernel__periodicity';call set_search_params(reg,settings);error stop 'bad leaf accepted'
 case('bad_targets');settings%items(1)%name='n_targets';settings%items(1)%value=param(1._dp);call set_search_params(reg,settings);error stop 'real n_targets accepted'
 case('empty_kernel');value=param(kernel);error stop 'empty kernel accepted'
 end select
 kernel=constant_covariance(1.2_dp)*rbf_covariance(.8_dp)
 changed=kernel%with_parameter('k2__length_scale',[.4_dp,.7_dp,.9_dp])
 expected=constant_covariance(1.2_dp)*rbf_covariance([.4_dp,.7_dp,.9_dp])
 call require(changed%n_dims()==4.and.all(changed%bounds()==expected%bounds()),'ARD scalar broadcast preserves kernel bounds')
 call require(all(changed%matrix(x)==expected%matrix(x)),'nested ARD parameter value')
 value=param(kernel);kernel=kernel%with_parameter('k1__constant_value',[3._dp]);stored=value%as_gp_kernel()
 call require(maxval(abs(stored%theta()-log([1.2_dp,.8_dp])))<1.e-14_dp,'kernel parameter owns its expression')
 deallocate(settings%items);allocate(settings%items(4))
 settings%items(1)%name='kernel__length_scale';settings%items(1)%value=param(.4_dp)
 settings%items(2)%name='kernel';settings%items(2)%value=param(rbf_covariance())
 settings%items(3)%name='optimizer';settings%items(3)%value=param()
 settings%items(4)%name='alpha';settings%items(4)%value=param(.03_dp+0*y)
 call set_search_params(reg,settings);expected=rbf_covariance(.4_dp)
 call require(all(reg%kernel%matrix(x)==expected%matrix(x)).and.allocated(reg%alpha_values),'parameter parents precede nested updates')
 settings%items(1)%name='alpha';settings%items(1)%value=param(.1_dp)
 settings%items(2)%value=param();settings%items(3)%name='n_targets';settings%items(3)%value=param()
 settings%items(4)%name='normalize_y';settings%items(4)%value=param(.true.)
 call set_search_params(reg,settings)
 call require(.not.reg%kernel%is_set().and..not.allocated(reg%alpha_values).and.reg%normalize_y,'None kernel and scalar alpha reset')
 allocate(search%estimator,source=reg);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
 search%param_grid(1)%axes(1)%name='kernel';search%param_grid(1)%axes(1)%values=[param(rbf_covariance(.4_dp,.true.)),param(rbf_covariance(1._dp,.true.))]
 search%param_grid(1)%axes(2)%name='alpha';search%param_grid(1)%axes(2)%values=[param(.01_dp),param(.1_dp)]
 search%cv=3;search%scoring='neg_mean_squared_error';search%return_train_score=.true.;call search%fit(x,y)
 call require(size(search%cv_results_%params)==4.and.search%best_index_>0,'GP kernel-valued grid search')
 value=search%best_params_%get('kernel');stored=value%as_gp_kernel()
 call require(stored%is_set().and..not.allocated(reg%x_train_),'kernel-valued best params preserve caller')
 sampled%param_grid=search%param_grid;allocate(sampled%estimator,source=reg)
 sampled%n_iter=3;sampled%random_state=17;sampled%cv=3;sampled%scoring=search%scoring;call sampled%fit(x,y)
 call require(size(sampled%cv_results_%params)==3,'randomized GP kernel choices')
 search=grid_search_cv();allocate(search%estimator,source=clf);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
 search%param_grid(1)%axes(1)%name='kernel';search%param_grid(1)%axes(1)%values=[param(rbf_covariance(.4_dp,.true.)),param(rbf_covariance(1._dp,.true.))]
 search%param_grid(1)%axes(2)%name='max_iter_predict';search%param_grid(1)%axes(2)%values=[param(5),param(35)]
 search%cv=3;search%scoring='neg_log_loss';call search%fit(x,labels);p=search%predict_proba(x)
 call require(maxval(abs(sum(p,dim=2)-1))<1.e-12_dp,'GPC parameter-grid response delegation')
 allocate(pipe%steps(2));pipe%steps(1)%name='scale';allocate(pipe%steps(1)%model,source=scale)
 pipe%steps(2)%name='gp';allocate(pipe%steps(2)%model,source=reg)
 deallocate(settings%items);allocate(settings%items(2))
 settings%items(1)%name='gp__kernel__length_scale';settings%items(1)%value=param(.7_dp)
 settings%items(2)%name='gp__kernel';settings%items(2)%value=param(rbf_covariance())
 call set_search_params(pipe,settings);call pipe%fit(x,y)
 call require(size(pipe%predict(x))==24,'nested Pipeline kernel replacement and update')
 print *,'Gaussian-process parameter search: PASS'
end program
