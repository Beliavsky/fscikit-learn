program test_mean_shift_constructor
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:mean_shift,birch
 use sklearn_birch_estimators,only:make_clusterer
 use sklearn_pipeline,only:pipeline
 use sklearn_frozen,only:frozen_estimator
 use sklearn_feature_composition,only:feature_union,clone_model
 use sklearn_sparse,only:csr_from_dense
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,reset_search_clone
 use sklearn_search,only:grid_search_cv
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(mean_shift),target::model
 type(mean_shift)::direct
 type(pipeline)::pipe
 type(frozen_estimator)::frozen
 type(feature_union)::joined
 type(birch)::outer
 type(parameter_set)::settings
 type(grid_search_cv)::search
 class(*),allocatable::copy
 real(dp)::x(24,2),seeds(2,2),nan_bandwidth
 real(dp),allocatable::out(:,:)
 integer,allocatable::labels(:)
 integer::i
 character(32)::guard
 do i=1,24;x(i,:)=[real((i-1)/8,dp)*3,real(mod(i-1,8),dp)/100];end do
 seeds=x([1,9],:);model%bandwidth=.45_dp;model%cluster_all=.false.;model%seeds=seeds
 model%bin_seeding=.true.;model%min_bin_freq=1000
 call get_command_argument(1,guard)
 select case(guard)
 case('seed_width');model%seeds=seeds(:,:1);call model%fit(x);error stop 'seed width guard'
 case('empty');model%seeds=seeds(:0,:);call model%fit(x);error stop 'empty seed guard'
 case('far');model%seeds=seeds+100;call model%fit(x);error stop 'far seed guard'
 end select
 call model%fit(x);direct=model
 call direct%fit(x,seeds)
 call require(all(model%labels_==direct%labels_).and.all(model%cluster_centers_==direct%cluster_centers_),'stored constructor seeds match existing fit override')
 call require(any(model%labels_==-1).and.all(model%predict(x)>=0),'MeanShift fit noise and nearest-center prediction differ as Source')
 call clone_model(model,copy)
 select type(copy)
 type is(mean_shift)
  call require(allocated(copy%seeds).and..not.allocated(copy%labels_).and.copy%n_features_in_==0,'MeanShift clone seeds and cleared modes')
  copy%seeds=0;call require(all(model%seeds==seeds),'seed constructor copy owns storage')
 end select
 outer%n_clusters_estimator=make_clusterer(model);call reset_search_clone(outer)
 select type(m=>outer%n_clusters_estimator%estimator)
 type is(mean_shift)
  call require(allocated(m%seeds).and..not.allocated(m%cluster_centers_),'BIRCH global clone retains stored seeds')
 end select
 allocate(pipe%steps(1));pipe%steps(1)%name='mean';allocate(pipe%steps(1)%model,source=model)
 if(guard=='sparse')then;call pipe%fit(csr_from_dense(x));error stop 'CSR guard';end if
 if(guard=='weights')then;call pipe%fit(x,sample_weight=[(1._dp,i=1,24)]);error stop 'weights guard';end if
 labels=pipe%fit_predict(x)
 call require(all(labels==model%labels_).and.all(pipe%predict(x)==real(model%predict(x),dp)),'MeanShift pipeline fit_predict and component predictions')
 if(guard=='transform')then;out=pipe%transform(x);error stop 'transform guard';end if
 if(guard=='union')then
  allocate(joined%transformer_list(1));joined%transformer_list(1)%name='mean';allocate(joined%transformer_list(1)%model,source=model)
  out=joined%fit_transform(x);error stop 'union guard'
 end if
 call frozen%set_params(model)
 call require(all(frozen%predict_class(x)==model%predict(x)),'Frozen MeanShift component labels')
 allocate(settings%items(1));settings%items(1)%name='seeds';settings%items(1)%value=param(seeds)
 call set_search_params(model,settings);seeds=100
 call require(maxval(model%seeds)<4,'typed seeds own their matrix')
 settings%items(1)%value=param();call set_search_params(model,settings)
 call require(.not.allocated(model%seeds),'None clears constructor seeds')
 settings%items(1)%name='bandwidth';settings%items(1)%value=param()
 if(guard=='zero')settings%items(1)%value=param(0._dp)
 if(guard=='nan_bandwidth')then
  nan_bandwidth=ieee_value(0._dp,ieee_quiet_nan);settings%items(1)%value=param(nan_bandwidth)
 end if
 call set_search_params(model,settings)
 if(guard=='zero'.or.guard=='nan_bandwidth')error stop 'bandwidth guard'
 call require(model%bandwidth==-1,'typed None bandwidth')
 model%bin_seeding=.false.;model%min_bin_freq=1;model%max_iter=3
 allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='bandwidth';search%param_grid(1)%axes(1)%values=[param(.45_dp),param(1._dp)]
 search%cv=3;search%scorer_func=>score
 if(guard=='default_score')nullify(search%scorer_func)
 call search%fit(x);labels=search%predict_class(x)
 if(guard=='default_score')error stop 'default score guard'
 call require(size(labels)==24,'MeanShift typed custom-scored search')
 print *,'MeanShift constructor seeds, cloning, pipeline, frozen and search PASS'
contains
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=-100
  select type(model);type is(mean_shift);v=-real(size(model%cluster_centers_,1),dp);end select
 end function
end program
