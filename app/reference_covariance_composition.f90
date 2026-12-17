program reference_covariance_composition
 use sklearn_common,only:dp,require
 use sklearn_covariance
 use sklearn_covariance_bridge
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_composition,only:clone_model,model_unsupervised_score
 use sklearn_pipeline,only:pipeline
 use sklearn_search,only:grid_search_cv,param
 use sklearn_search_adapters,only:fit_search_native,set_search_params
 use sklearn_parameter_space,only:parameter_set
 use sklearn_preprocessing,only:standard_scaler
 implicit none
 class(*),allocatable::base,model
 type(pipeline)::inner
 type(standard_scaler)::scale
 type(grid_search_cv)::search
 type(parameter_set)::params
 type(composition_matrix)::query
 real(dp),allocatable::x(:,:),q(:,:)
 integer::u,v,n,p,nq,family,setting,workflow,i
 character(512)::file
 character(48)::prefix
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,nq,family,setting,workflow
 allocate(x(n,p),q(nq,p))
 do i=1,n
  read(u,*)x(i,:)
 end do
 do i=1,nq
  read(u,*)q(i,:)
 end do
 close(u)
 select case(family)
 case(1);allocate(empirical_covariance::base)
 case(2);allocate(shrunk_covariance::base)
 case(3);allocate(ledoit_wolf::base)
 case(4);allocate(oas::base)
 case(5);allocate(graphical_lasso::base)
 case(6);allocate(graphical_lasso_cv::base)
 case(7);allocate(min_cov_det::base)
 end select
 allocate(params%items(1));params%items(1)%name='assume_centered';params%items(1)%value=param(setting==1)
 call set_search_params(base,params)
 select type(m=>base)
 type is(shrunk_covariance);m%shrinkage=.23_dp;m%store_precision=setting==0
 type is(ledoit_wolf);m%block_size=2;m%store_precision=setting==0
 type is(oas);m%store_precision=setting==0
 type is(empirical_covariance);m%store_precision=setting==0
 type is(graphical_lasso);m%alpha=.08_dp
 type is(graphical_lasso_cv);m%alphas=[.03_dp,.08_dp,.2_dp];m%cv=3
 type is(min_cov_det);m%random_state=42;m%support_fraction=.8_dp;m%store_precision=setting==0
 end select
 scale%with_mean=.false.
 prefix=''
 if(workflow==0)then
  allocate(model,source=base)
 else
  allocate(inner%steps(2));inner%steps(1)%name='scale';allocate(inner%steps(1)%model,source=scale)
  inner%steps(2)%name='cov';allocate(inner%steps(2)%model,source=base);prefix='cov__'
  if(workflow==2)then
   allocate(pipeline::model)
   select type(m=>model)
   type is(pipeline)
    allocate(m%steps(1));m%steps(1)%name='inner';allocate(m%steps(1)%model,source=inner)
   end select
   prefix='inner__cov__'
  else
   allocate(model,source=inner)
  end if
 end if
 call fit_search_native(model,x)
 query%dense=q
 write(v,*)model_unsupervised_score(model,query)
 allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name=trim(prefix)//'assume_centered'
 search%param_grid(1)%axes(1)%values=[param(.false.),param(.true.)]
 search%cv=3;search%scoring='auto';call search%fit(x)
 write(v,*)search%best_index_,search%best_score_
 write(v,*)search%cv_results_%mean_test_score(:,1)
 write(v,*)search%cv_results_%std_test_score(:,1)
 write(v,*)search%cv_results_%rank_test_score(:,1)
 write(v,*)search%score(q)
 close(v)
end program
