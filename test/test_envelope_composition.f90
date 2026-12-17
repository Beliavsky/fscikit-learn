program test_envelope_composition
 use sklearn_common,only:dp,require
 use sklearn_robust_covariance,only:elliptic_envelope
 use sklearn_outlier_bridge,only:outlier_supported,outlier_score_supported
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_feature_composition,only:clone_model
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_search,only:grid_search_cv,param
 use sklearn_metrics,only:accuracy_score
 implicit none
 type(elliptic_envelope)::e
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
  x(i,:)=[sin(real(i,dp)),cos(.3_dp*i),sin(.7_dp*i)]
 end do
 w=1;w(1)=0;w(2)=-.3_dp;a=csr_from_dense(x)
 e%random_state=42;e%store_precision=.false.;e%support_fraction=.7_dp
 call e%fit(x);call clone_model(e,fresh)
 select type(m=>fresh)
 type is(elliptic_envelope)
  call require(.not.allocated(m%location_).and..not.allocated(m%covariance_).and..not.allocated(m%support_), &
   'envelope clone clears fitted covariance and support')
  call require(.not.m%store_precision.and.m%support_fraction==.7_dp,'envelope clone retains constructor')
 end select
 allocate(chain%steps(2));scale%with_mean=.false.
 chain%steps(1)%name='scale';allocate(chain%steps(1)%model,source=scale)
 chain%steps(2)%name='detector';allocate(chain%steps(2)%model,source=fresh)
 call require(outlier_supported(chain).and.outlier_score_supported(chain).and.chain%bridge_supports('score'), &
  'envelope outlier and default-score capabilities')
 if(mode=='fit_weights')call chain%fit(x,sample_weight=w)
 if(mode=='sparse_fit')call chain%fit(a)
 labels=chain%fit_predict(x);y=real(labels,dp);y(:5)=-y(:5)
 if(mode=='sparse_query')scores=chain%predict(a)
 if(mode=='probability')dec=chain%predict_proba(x)
 if(mode=='missing_y')value=chain%score(x)
 if(mode=='zero_score_weights')then
  w=0;value=chain%score(x,y,w)
 end if
 value=accuracy_score(y,labels,sample_weight=w)
 call require(abs(chain%score(x,y,w)-value)<1.e-14_dp,'envelope weighted default score')
 call require(abs(chain%score_mutable(x,reshape(y,[36,1]),w)-value)<1.e-14_dp,'envelope mutable matrix score')
 allocate(nested%steps(1));nested%steps(1)%name='inner';allocate(nested%steps(1)%model,source=chain)
 call nested%fit(x)
 call require(abs(nested%score(x,y,w)-value)<1.e-14_dp,'nested envelope score')
 allocate(search%estimator,source=chain);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='detector__contamination';search%param_grid(1)%axes(1)%values=[param(.1_dp),param(.3_dp)]
 search%cv=3;search%scoring='auto';call search%fit(x,y)
 scores=search%score_samples(x);dec=search%decision_function(x)
 call require(size(scores)==36.and.size(dec,2)==1,'envelope search response delegation')
 print *,'EllipticEnvelope pipelines, cloning, weights and default-score search: PASS'
end program
