program test_lof_composition
 use sklearn_common,only:dp,require
 use sklearn_outlier,only:local_outlier_factor
 use sklearn_outlier_bridge,only:outlier_supported,outlier_method_supported
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_feature_composition,only:clone_model
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_search,only:grid_search_cv,param
 implicit none
 type(local_outlier_factor)::e
 type(standard_scaler)::scale
 type(pipeline)::chain,nested
 type(grid_search_cv)::search
 type(csr_matrix)::a
 class(*),allocatable::fresh
 real(dp)::x(36,3),w(36),y(36),value
 real(dp),allocatable::scores(:),dec(:,:)
 integer,allocatable::labels(:)
 integer::i
 character(32)::mode
 call get_command_argument(1,mode)
 do i=1,36
  x(i,:)=[sin(real(i,dp)),cos(.3_dp*i),sin(.7_dp*i)];y(i)=2*mod(i,2)-1
 end do
 w=1;a=csr_from_dense(x);e%n_neighbors=5;e%contamination=.2_dp
 call e%fit(x);call clone_model(e,fresh)
 select type(m=>fresh)
 type is(local_outlier_factor)
  call require(.not.allocated(m%negative_outlier_factor_).and..not.allocated(m%x_).and.m%n_neighbors==5, &
   'LOF clone clears learned neighborhoods and retains constructor')
 end select
 allocate(chain%steps(2));scale%with_mean=.false.
 chain%steps(1)%name='scale';allocate(chain%steps(1)%model,source=scale)
 chain%steps(2)%name='detector';allocate(chain%steps(2)%model,source=fresh)
 call require(outlier_supported(chain).and.chain%bridge_supports('fit_predict'),'training LOF fit_predict capability')
 call require(.not.chain%bridge_supports('predict').and..not.chain%bridge_supports('decision_function').and. &
  .not.chain%bridge_supports('score_samples'),'training LOF query capabilities are absent')
 if(mode=='fit_weights')call chain%fit(x,sample_weight=w)
 labels=chain%fit_predict(a)
 if(mode=='training_predict')scores=chain%predict(a)
 if(mode=='training_samples')scores=chain%score_samples(a)
 if(mode=='training_decision')dec=chain%decision_function(a)
 if(mode=='training_scorer')then
  allocate(search%estimator,source=chain);search%cv=3;search%scoring='roc_auc';call search%fit(x,y)
 end if
 select type(m=>chain%steps(2)%model)
 type is(local_outlier_factor)
  call require(all(labels==merge(-1,1,m%negative_outlier_factor_<m%offset_)),'LOF training labels use fitted factors')
  m%novelty=.true.
 end select
 call require(chain%bridge_supports('predict').and.chain%bridge_supports('decision_function').and. &
  chain%bridge_supports('score_samples').and..not.chain%bridge_supports('fit_predict'),'LOF novelty method switching')
 if(mode=='novel_fit_predict')labels=chain%fit_predict(x)
 if(mode=='default')value=chain%score(x,y)
 if(mode=='probability')dec=chain%predict_proba(x)
 scores=chain%score_samples(a);dec=chain%decision_function_mutable(a)
 call require(all(abs(chain%predict_class_mutable(a))==1),'LOF mutable novelty labels')
 allocate(nested%steps(1));nested%steps(1)%name='inner';allocate(nested%steps(1)%model,source=chain)
 call nested%fit(a);scores=nested%score_samples(a)
 call require(size(scores)==36.and..not.nested%bridge_supports('fit_predict'),'nested novelty fit without fit_predict')
 allocate(search%estimator,source=nested);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='inner__detector__n_neighbors';search%param_grid(1)%axes(1)%values=[param(3),param(7)]
 search%cv=3;search%scoring='roc_auc';call search%fit(x,y)
 scores=search%score_samples(x);dec=search%decision_function(x)
 call require(size(scores)==36.and.size(dec,2)==1,'LOF search novelty responses')
 print *,'LocalOutlierFactor training/novelty pipeline, clone and search: PASS'
end program
