program test_covariance_composition
 use sklearn_common,only:dp,require
 use sklearn_covariance
 use sklearn_covariance_bridge
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_composition,only:clone_model,model_unsupervised_score
 use sklearn_pipeline,only:pipeline
 use sklearn_search,only:grid_search_cv,param
 use sklearn_search_adapters,only:fit_search_native,set_search_params
 use sklearn_parameter_space,only:parameter_set
 use sklearn_frozen,only:frozen_estimator
 use sklearn_sparse,only:csr_from_dense
 implicit none
 class(*),allocatable,target::base,fresh
 type(pipeline)::chain,nested
 type(frozen_estimator)::view
 type(composition_matrix)::input,query
 type(parameter_set)::params
 real(dp)::x(36,3),value,w(36)
 real(dp),allocatable::discard(:)
 logical::handled
 integer::i,family,selected
 character(40)::mode,arg
 call get_command_argument(1,mode);call get_command_argument(2,arg);selected=0
 if(len_trim(arg)>0)read(arg,*)selected
 do i=1,36
  x(i,:)=[sin(real(i,dp)),cos(.3_dp*i),sin(.7_dp*i)]
 end do
 input%dense=x;query%dense=x(:7,:);w=1
 do family=1,7
  if(selected/=0.and.selected/=family)cycle
 select case(family)
 case(1);allocate(empirical_covariance::base)
 case(2);allocate(shrunk_covariance::base)
 case(3);allocate(ledoit_wolf::base)
 case(4);allocate(oas::base)
 case(5);allocate(graphical_lasso::base)
 case(6);allocate(graphical_lasso_cv::base)
 case(7);allocate(min_cov_det::base)
 end select
  call exercise_parameters(base)
  view%estimator=>base
  if(mode=='unfitted')call view%fit()
  call require(.not.view%is_fitted(),'new covariance is unfitted')
  call fit_covariance_storage(base,input)
  value=model_unsupervised_score(base,query)
  call require(view%is_fitted().and.view%bridge_features()==3,'frozen covariance fitted metadata')
  call require(view%has_method('score').and.view%has_method('score_unsupervised'),'covariance score capability')
  call require(.not.view%has_method('predict').and..not.view%has_method('transform').and..not.view%has_method('score_samples'), &
   'covariance exposes no prediction/transform/sample response')
  call view%fit();call require(abs(view%score(x(:7,:))-value)<1.e-12_dp,'frozen covariance delegates score')
  call clone_model(base,fresh)
  call require(.not.covariance_fitted(fresh),'clone clears learned covariance')
  select type(m=>fresh)
  type is(graphical_lasso_cv)
   call require(.not.allocated(m%cv_results_%mean_test_score).and..not.allocated(m%costs_).and..not.allocated(m%cv_splits_), &
    'GraphicalLassoCV clone clears scores, costs and fitted folds')
   call require(m%alpha==.01_dp.and.m%alpha_==0.and.m%best_score_==0,'GraphicalLassoCV clone clears selected alpha/score')
   call require(allocated(m%alphas).and.m%cv==3.and.m%n_refinements==2,'GraphicalLassoCV clone retains configuration')
  type is(min_cov_det)
   call require(.not.allocated(m%raw_covariance_).and..not.allocated(m%raw_support_),'MinCovDet clone clears raw estimates')
   call require(m%random_state==42.and.m%support_fraction==.8_dp,'MinCovDet clone retains seed/fraction')
  end select
  allocate(chain%steps(1));chain%steps(1)%name='cov';allocate(chain%steps(1)%model,source=fresh)
  if(mode=='fit_weights')call chain%fit(x,sample_weight=w)
  if(mode=='sparse_fit')call chain%fit(csr_from_dense(x))
  call chain%fit(x)
  if(mode=='score_weights')value=chain%score(x,w,w)
  if(mode=='sparse_score')value=chain%score(csr_from_dense(x))
  if(mode=='predict')discard=chain%predict(x)
  if(mode=='score_samples')discard=chain%score_samples(x)
  call require(abs(chain%score(x(:7,:))-value)<1.e-12_dp,'pipeline covariance score')
  call require(abs(chain%score(x(:7,:),w(:7))-value)<1.e-12_dp,'covariance ignores target')
  allocate(nested%steps(1));nested%steps(1)%name='inner';allocate(nested%steps(1)%model,source=chain)
  call nested%fit(x)
  call require(abs(nested%score(x(:7,:))-value)<1.e-12_dp,'nested covariance score')
  deallocate(chain%steps,nested%steps,base,fresh)
 end do
 print *,'Seven covariance families: pipeline, clone and Frozen contracts PASS'
contains
 subroutine put(model,name,value)
  use sklearn_parameter_space,only:parameter_value
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  call set_covariance_parameter(model,name,value,handled)
  call require(handled,'covariance typed constructor setter')
 end subroutine
 subroutine exercise_parameters(model)
  class(*),intent(inout)::model
  call put(model,'assume_centered',param(.true.))
  select type(m=>model)
  type is(empirical_covariance)
   call put(model,'store_precision',param(.false.));call require(.not.m%store_precision,'empirical store_precision setter')
  type is(shrunk_covariance)
   call put(model,'store_precision',param(.false.));call put(model,'shrinkage',param(.23_dp))
   call require(m%shrinkage==.23_dp.and..not.m%store_precision,'shrunk constructor setters')
  type is(ledoit_wolf)
   call put(model,'store_precision',param(.false.));call put(model,'block_size',param(2))
   call require(m%block_size==2.and..not.m%store_precision,'LedoitWolf constructor setters')
  type is(oas)
   call put(model,'store_precision',param(.false.));call require(.not.m%store_precision,'OAS store_precision setter')
  type is(min_cov_det)
   call put(model,'store_precision',param(.false.));call put(model,'support_fraction',param())
   call require(m%support_fraction==0,'MinCovDet None fraction normalization')
   call put(model,'support_fraction',param(.8_dp));call put(model,'random_state',param(42))
   call require(m%support_fraction==.8_dp.and.m%random_state==42.and..not.m%store_precision,'MCD constructor setters')
  type is(graphical_lasso_cv)
   call put(model,'alphas',param(3));call require(m%n_alphas==3.and..not.allocated(m%alphas),'integer alpha grid')
   call put(model,'alphas',param([.03_dp,.08_dp,.2_dp]));call require(size(m%alphas)==3,'explicit alpha grid')
   call put(model,'cv',param());call require(m%cv==5,'None CV normalization')
   call put(model,'cv',param(3));call put(model,'n_refinements',param(2))
   call require(m%cv==3.and.m%n_refinements==2,'CV constructor setters')
  type is(graphical_lasso)
   call put(model,'alpha',param(.08_dp));call put(model,'covariance',param('precomputed'))
   call require(m%covariance=='precomputed'.and.m%alpha==.08_dp,'graphical constructor setters')
   call put(model,'covariance',param());call require(m%covariance=='empirical','None covariance normalization')
  end select
  select type(m=>model)
  class is(graphical_lasso)
   call put(model,'mode',param('cd'));call put(model,'tol',param(1.e-5_dp));call put(model,'enet_tol',param(1.e-5_dp))
   call put(model,'max_iter',param(100));call put(model,'eps',param(epsilon(1._dp)))
   call require(m%mode=='cd'.and.m%tol==1.e-5_dp.and.m%enet_tol==1.e-5_dp.and.m%max_iter==100,'graphical shared setters')
  end select
 end subroutine
end program
