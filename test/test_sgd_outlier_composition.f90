program test_sgd_outlier_composition
 use sklearn_common,only:dp,require
 use sklearn_sgd_one_class,only:sgd_one_class_svm
 use sklearn_isolation_bridge,only:outlier_supported
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_feature_composition,only:clone_model
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_search,only:grid_search_cv,param
 implicit none
 type(sgd_one_class_svm)::e
 type(standard_scaler)::scale
 type(pipeline)::chain,nested
 type(grid_search_cv)::search
 type(csr_matrix)::a
 class(*),allocatable::fresh
 real(dp)::x(36,3),w(36),y(36),value
 real(dp),allocatable::scores(:),dec(:,:),predicted(:)
 integer,allocatable::labels(:)
 integer::i
 character(32)::mode
 call get_command_argument(1,mode)
 do i=1,36
  x(i,:)=[sin(real(i,dp)),cos(.3_dp*i),sin(.7_dp*i)];y(i)=mod(i,2)
 end do
 w=1;w(1)=0;a=csr_from_dense(x)
 e%max_iter=8;e%tol=-1;e%average=5;e%warm_start=.true.;e%random_state=42
 call e%fit(x)
 call clone_model(e,fresh)
 select type(m=>fresh)
 type is(sgd_one_class_svm)
  call require(.not.allocated(m%coef_).and.m%warm_start.and.m%average==5.and.m%t_==1,'outlier clone clears averaged fitted state and retains constructor controls')
 end select
 allocate(chain%steps(2));scale%with_mean=.false.
 chain%steps(1)%name='scale';allocate(chain%steps(1)%model,source=scale)
 chain%steps(2)%name='detector';allocate(chain%steps(2)%model,source=fresh)
 call require(outlier_supported(chain).and..not.chain%bridge_supports('score'),'outlier tag without default score')
 call require(chain%bridge_supports('decision_function').and..not.chain%bridge_supports('predict_proba'),'outlier response capabilities')
 labels=chain%fit_predict(a,sample_weight=w);predicted=chain%predict(a)
 call require(all(labels==int(predicted)),'outlier Pipeline fit_predict and predict')
 scores=chain%score_samples(a);dec=chain%decision_function(a)
 select type(m=>chain%steps(2)%model)
 type is(sgd_one_class_svm)
  call require(all(dec(:,1)==scores-m%offset_),'outlier Pipeline decision offset')
 end select
 call require(all(chain%predict_class_mutable(a)==labels),'mutable outlier prediction')
 if(mode=='default')value=chain%score(x)
 if(mode=='default_y')value=chain%score(x,y)
 if(mode=='probability')dec=chain%predict_proba(x)
 allocate(nested%steps(1));nested%steps(1)%name='inner';allocate(nested%steps(1)%model,source=chain)
 ! Refit a nested warm-start estimator.
 call nested%fit(x,sample_weight=w);call chain%fit(x,sample_weight=w);scores=nested%score_samples(x)
 call require(all(nested%predict_class(x)==chain%predict_class(x)),'nested outlier responses')
 allocate(search%estimator,source=chain);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='detector__nu';search%param_grid(1)%axes(1)%values=[param(.3_dp),param(.7_dp)]
 search%cv=3;search%scoring='roc_auc'
 call search%fit(x,y,w);scores=search%score_samples(x);dec=search%decision_function(x)
 call require(size(scores)==36.and.size(dec,2)==1,'outlier search scoring and decision delegation')
 call require(all(abs(search%predict_class(x))==1),'outlier search labels without classifier tag')
 print *,'SGDOneClassSVM pipeline, weights, outlier tags, cloning and named search: PASS'
end program
