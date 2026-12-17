program test_frozen_outliers
 use sklearn_common,only:dp,require
 use sklearn_outlier_bridge,only:fit_outlier_storage
 use sklearn_isolation_forest,only:isolation_forest
 use sklearn_sgd_one_class,only:sgd_one_class_svm
 use sklearn_kernel_svm,only:one_class_svm
 use sklearn_robust_covariance,only:elliptic_envelope
 use sklearn_outlier,only:local_outlier_factor
 use sklearn_frozen,only:frozen_estimator
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:clone_model
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_response_storage,only:matrix_prediction
 use sklearn_sparse,only:csr_from_dense
 implicit none
 class(*),allocatable,target::base,copied
 type(isolation_forest),target::unfitted_target
 type(frozen_estimator),target::view,inner
 class(frozen_estimator),pointer::alias
 type(pipeline)::chain
 type(composition_matrix)::input,query
 type(matrix_prediction)::response
 real(dp)::x(36,3),q(7,3),y(7),w(7)
 real(dp),allocatable::old(:),now(:)
 integer::family,i,selected
 character(32)::mode,arg
 call get_command_argument(1,mode);call get_command_argument(2,arg);selected=0
 if(len_trim(arg)>0)read(arg,*)selected
 do i=1,36
  x(i,:)=[sin(real(i,dp)),cos(.3_dp*i),sin(.7_dp*i)]
 end do
 q=x(:7,:);input%dense=x;query%dense=q;y=[1.,-1.,1.,-1.,1.,-1.,1.];w=1;w(2)=-.2_dp
 do family=1,6
  if(selected/=0.and.selected/=family)cycle
  select case(family)
  case(1)
   allocate(isolation_forest::base)
   select type(m=>base)
   type is(isolation_forest);m%n_estimators=3;m%random_state=42
   end select
  case(2)
   allocate(sgd_one_class_svm::base)
   select type(m=>base)
   type is(sgd_one_class_svm);m%max_iter=8;m%tol=-1;m%random_state=42
   end select
  case(3);allocate(one_class_svm::base)
  case(4)
   allocate(elliptic_envelope::base)
   select type(m=>base)
   type is(elliptic_envelope);m%random_state=42
   end select
  case(5,6)
   allocate(local_outlier_factor::base)
   select type(m=>base)
   type is(local_outlier_factor);m%n_neighbors=5;m%novelty=family==5
   end select
  end select
  view%estimator=>base
  call require(.not.view%is_fitted(),'unfitted outlier wrapper state')
  if(mode=='unfitted')call view%fit()
  call fit_outlier_storage(base,input)
  call require(view%is_fitted().and.view%bridge_features()==3.and.view%has_method('outlier'),'frozen outlier fitted state and tags')
  alias=>view%clone();call require(associated(alias,view),'frozen outlier wrapper clone aliases self')
  inner%estimator=>view
  call require(inner%is_fitted().and.inner%bridge_features()==3,'nested frozen outlier fitted state')
  call view%fit(42,'ignored',sample_weight=-1)
  call require(.not.view%has_method('fit_predict').and..not.view%has_method('fit_transform'),'frozen outliers suppress fit responses')
  if(mode=='class_metadata')old=real(view%get_classes(),dp)
  if(mode=='default')now=[view%score(q,y)]
  if(mode=='training_predict')now=view%predict(q)
  if(mode=='training_samples')now=view%score_samples(q)
  if(mode=='training_decision')response=view%response_matrix(q,'decision_function')
  if(mode=='sparse_query')now=view%score_samples(csr_from_dense(q))
  allocate(chain%steps(1));chain%steps(1)%name='frozen';allocate(chain%steps(1)%model,source=view)
  if(mode=='fit_predict')then
   response%values=reshape(real(chain%fit_predict(x),dp),[36,1])
  end if
  call clone_model(chain,copied)
  select type(m=>copied)
  type is(pipeline)
   call require(m%is_fitted().and.m%bridge_features()==3,'cloned frozen pipeline stays fitted with live features')
   if(family/=6)then
    old=m%score_samples(q);response=m%bridge_response_readonly(query,'predict')
    call require(size(old)==7.and.size(response%values,2)==1,'frozen pipeline responses without refit')
   end if
  end select
  if(family/=6)then
   old=view%score_samples(q);response=view%response_matrix(q,'predict')
   call require(all(abs(response%values)==1),'frozen outlier response labels')
   response=view%bridge_response_mutable(query,'decision_function')
   now=view%score_samples_mutable(q);call require(maxval(abs(now-old))<1.e-12_dp,'frozen mutable samples')
  else
   call require(.not.view%has_method('predict').and..not.view%has_method('score_samples'),'frozen training LOF methods absent')
  end if
  if(family==4)then
   call require(view%has_method('score'),'frozen envelope default score')
   old=[view%score(q,y,w)];now=[view%score_mutable(q,y,w)]
   call require(maxval(abs(old-now))<1.e-14_dp,'frozen envelope readonly/mutable signed-weight score')
  else
   call require(.not.view%has_method('score'),'other frozen outliers have no default score')
  end if
  if(family==1)then
   call chain%fit(x)
   select type(m=>chain%steps(1)%model)
   type is(frozen_estimator);m%estimator=>unfitted_target
   end select
   call require(.not.chain%is_fitted(),'replaced unfitted frozen target invalidates pipeline fitted state')
   if(mode=='rebound_pipeline')call chain%fit(x)
  end if
  deallocate(chain%steps,copied,base)
 end do
 print *,'Frozen outlier fitted state, no-op fit, aliases, capabilities and cloned pipelines: PASS'
end program
