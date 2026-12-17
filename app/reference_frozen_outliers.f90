program reference_frozen_outliers
 use sklearn_common,only:dp
 use sklearn_isolation_forest,only:isolation_forest
 use sklearn_sgd_one_class,only:sgd_one_class_svm
 use sklearn_kernel_svm,only:one_class_svm
 use sklearn_robust_covariance,only:elliptic_envelope
 use sklearn_outlier,only:local_outlier_factor
 use sklearn_outlier_bridge,only:fit_outlier_storage,outlier_leaf,outlier_supported,outlier_score_supported
 use sklearn_frozen,only:frozen_estimator
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_feature_composition,only:clone_model,model_score_samples
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_response_storage,only:matrix_prediction
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_search,only:grid_search_cv
 use sklearn_search_adapters,only:search_pairwise
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 class(*),allocatable,target::base,leaf,model,copied
 type(frozen_estimator),target::view,inner
 class(frozen_estimator),pointer::alias
 type(pipeline)::outer
 type(standard_scaler)::scale
 type(grid_search_cv)::search
 type(composition_matrix)::query
 type(matrix_prediction)::response
 real(dp),allocatable::x(:,:),x2(:,:),q(:,:),y(:),w(:)
 integer::u,v,n,p,family,topology,storage,job,scorer,seed,pre,i,phase
 character(512)::file
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,family,topology,storage,job,scorer,seed,pre
 allocate(x(n,p),x2(n,p),q(7,p),y(7),w(7))
 do i=1,n
  read(u,*)x(i,:)
 end do
 do i=1,n
  read(u,*)x2(i,:)
 end do
 do i=1,7
  read(u,*)q(i,:)
 end do
 read(u,*)y;read(u,*)w;close(u)
 select case(family)
 case(0)
  allocate(isolation_forest::leaf)
  select type(m=>leaf)
  type is(isolation_forest);m%n_estimators=3;m%max_samples=16;m%random_state=seed
  end select
 case(1)
  allocate(sgd_one_class_svm::leaf)
  select type(m=>leaf)
  type is(sgd_one_class_svm);m%nu=.4_dp;m%eta0=.03_dp;m%max_iter=8;m%tol=-1;m%average=5;m%random_state=seed
  end select
 case(2)
  allocate(one_class_svm::leaf)
  select type(m=>leaf)
  type is(one_class_svm)
   m%nu=.4_dp;m%gamma=.4_dp
   if(pre==1)m%kernel='precomputed'
  end select
 case(3)
  allocate(elliptic_envelope::leaf)
  select type(m=>leaf)
  type is(elliptic_envelope);m%random_state=seed;m%contamination=.2_dp;m%support_fraction=.7_dp
  end select
 case(4,5)
  allocate(local_outlier_factor::leaf)
  select type(m=>leaf)
  type is(local_outlier_factor)
   m%n_neighbors=5;m%contamination=.2_dp;m%novelty=family==4
   if(pre==1)then
    m%metric='precomputed';m%algorithm='brute'
   end if
  end select
 end select
 if(topology==2)then
  allocate(pipeline::base)
  select type(m=>base)
  type is(pipeline)
   allocate(m%steps(2));scale%with_mean=.false.;m%steps(1)%name='scale';allocate(m%steps(1)%model,source=scale)
   m%steps(2)%name='detector';allocate(m%steps(2)%model,source=leaf)
  end select
 else
  allocate(base,source=leaf)
 end if
 call fit_base(x)
 view%estimator=>base
 if(topology==3)then
  inner%estimator=>base;view%estimator=>inner
 end if
 if(topology==1.or.topology==4)then
  allocate(outer%steps(1));outer%steps(1)%name='frozen';allocate(outer%steps(1)%model,source=view)
  if(topology==4)then
   allocate(pipeline::model)
   select type(m=>model)
   type is(pipeline)
    allocate(m%steps(1));m%steps(1)%name='inner';allocate(m%steps(1)%model,source=outer)
   end select
  else
   allocate(model,source=outer)
  end if
 else
  allocate(model,source=view)
 end if
 if(storage==0)then
  query%dense=q
 else
  query%sparse=stored(q,pre==1)
 end if
 call identity_check(view)
 call fit_view(model,x)
 call clone_model(model,copied)
 call emit('base_before',state(base))
 call snapshot(model,'before_')
 call snapshot(copied,'copy_before_')
 call view%fit(42,'ignored',sample_weight=ieee_value(0._dp,ieee_quiet_nan))
 call fit_view(model,x2)
 call emit('base_ignored',state(base));call snapshot(model,'ignored_')
 if(job==1)then
  allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(0))
  search%cv=3;search%return_train_score=.true.
  select case(scorer)
  case(0);search%scorer_func=>fit_statistic;call search%fit(x)
  case(1);search%scoring='roc_auc';call search%fit(x,targets(n))
  case(2);search%scoring='average_precision';call search%fit(x,targets(n))
  case(3);search%scoring='accuracy';call search%fit(x,targets(n))
  case(4);search%scoring='auto';call search%fit(x,targets(n))
  end select
  call emit('cv_meta',real([search%best_index_,search%n_splits_],dp));call emit('cv_best',[search%best_score_])
  call emit('cv_mean',search%cv_results_%mean_test_score(:,1));call emit('cv_std',search%cv_results_%std_test_score(:,1))
  call emit('cv_ranks',real(search%cv_results_%rank_test_score(:,1),dp))
  call emit('cv_train',reshape(search%cv_results_%split_train_score(:,:,1),[3]))
  call emit('cv_test',reshape(search%cv_results_%split_test_score(:,:,1),[3]))
  call snapshot(search%best_estimator_,'best_before_')
 end if
 call fit_base(x2)
 call emit('base_after',state(base))
 call snapshot(model,'after_');call snapshot(copied,'copy_after_')
 if(job==1)call snapshot(search%best_estimator_,'best_after_')
 close(v)
contains
 subroutine fit_base(a)
  real(dp),intent(in)::a(:,:)
  type(composition_matrix)::input
  if(storage==1.and.(family==2.or.family>=4))then
   input%sparse=stored(a,pre==1)
  else
   input%dense=a
  end if
  select type(m=>base)
  type is(pipeline)
   if(allocated(input%dense))then
    call m%fit(input%dense)
   else
    call m%fit(input%sparse)
   end if
  class default;call fit_outlier_storage(m,input)
  end select
 end subroutine
 subroutine fit_view(owner,a)
  class(*),intent(inout)::owner
  real(dp),intent(in)::a(:,:)
  select type(m=>owner)
  type is(frozen_estimator);call m%fit(a,targets(size(a,1)),sample_weight=targets(size(a,1)))
  type is(pipeline);call m%fit(a,targets(size(a,1)),sample_weight=targets(size(a,1)))
  end select
 end subroutine
 subroutine identity_check(owner)
  type(frozen_estimator),target,intent(inout)::owner
  alias=>owner%clone()
  call emit('identity',[real(merge(1,0,associated(alias,owner)),dp)])
 end subroutine
 recursive function state(owner)result(values)
  class(*),intent(in)::owner
  real(dp),allocatable::values(:)
  select type(m=>owner)
  type is(frozen_estimator);values=state(m%estimator)
  type is(pipeline);values=state(m%steps(size(m%steps))%model)
  type is(isolation_forest);values=[real(m%n_features_in_,dp),real(m%n_estimators_,dp),m%offset_,sum(m%estimators_(1)%nodes_%threshold)]
  type is(sgd_one_class_svm);values=[real(m%n_features_in_,dp),m%t_,m%offset_,sum(m%coef_)]
  type is(one_class_svm);values=[real(m%n_features_in_,dp),real(size(m%support_),dp),m%offset_,sum(m%dual_coef_)]
  type is(elliptic_envelope);values=[real(m%n_features_in_,dp),real(count(m%support_),dp),m%offset_,sum(m%covariance_)]
  type is(local_outlier_factor);values=[real(m%n_features_in_,dp),real(m%n_neighbors_,dp),m%offset_,sum(m%negative_outlier_factor_)]
  end select
 end function
 subroutine snapshot(owner,prefix)
  class(*),intent(inout)::owner
  character(*),intent(in)::prefix
  type(matrix_prediction)::r
  call emit(prefix//'state',state(owner))
  select type(m=>owner)
  type is(frozen_estimator)
   call emit(prefix//'caps',real([merge(1,0,m%is_fitted()),merge(1,0,m%has_method('outlier')), &
    merge(1,0,m%has_method('predict')),merge(1,0,m%has_method('decision_function')),merge(1,0,m%has_method('score_samples')), &
    merge(1,0,m%has_method('score')),merge(1,0,m%has_method('fit_predict')),merge(1,0,m%has_method('fit_transform')), &
    merge(1,0,m%bridge_pairwise()),m%bridge_features(),m%bridge_kind()],dp))
   if(m%has_method('predict'))then
    r=m%bridge_response_readonly(query,'predict');call emit(prefix//'predict',r%values(:,1))
    r=m%bridge_response_mutable(query,'predict');call emit(prefix//'mutable_predict',r%values(:,1))
    r=m%bridge_response_readonly(query,'decision_function');call emit(prefix//'decision',r%values(:,1))
    r=m%bridge_response_mutable(query,'decision_function');call emit(prefix//'mutable_decision',r%values(:,1))
    call emit(prefix//'scores',m%bridge_samples_storage(query));call emit(prefix//'mutable_scores',m%bridge_samples_mutable(query))
   end if
   if(m%has_method('score'))then
    call emit(prefix//'score',[m%bridge_score_readonly(query,reshape(y,[7,1]),w,.true.)])
    call emit(prefix//'mutable_score',[m%bridge_score_mutable(query,reshape(y,[7,1]),w,.true.)])
   end if
  type is(pipeline)
   call emit(prefix//'caps',real([merge(1,0,m%is_fitted()),merge(1,0,m%bridge_supports('outlier')), &
    merge(1,0,m%bridge_supports('predict')),merge(1,0,m%bridge_supports('decision_function')),merge(1,0,m%bridge_supports('score_samples')), &
    merge(1,0,m%bridge_supports('score')),merge(1,0,m%bridge_supports('fit_predict')),merge(1,0,m%bridge_supports('fit_transform')), &
    merge(1,0,m%bridge_pairwise()),m%bridge_features(),m%bridge_kind()],dp))
   if(m%bridge_supports('predict'))then
    r=m%bridge_response_readonly(query,'predict');call emit(prefix//'predict',r%values(:,1))
    r=m%bridge_response_mutable(query,'predict');call emit(prefix//'mutable_predict',r%values(:,1))
    r=m%bridge_response_readonly(query,'decision_function');call emit(prefix//'decision',r%values(:,1))
    r=m%bridge_response_mutable(query,'decision_function');call emit(prefix//'mutable_decision',r%values(:,1))
    call emit(prefix//'scores',m%bridge_samples_storage(query));call emit(prefix//'mutable_scores',m%bridge_samples_mutable(query))
   end if
   if(m%bridge_supports('score'))then
    call emit(prefix//'score',[m%bridge_score_readonly(query,reshape(y,[7,1]),w,.true.)])
    call emit(prefix//'mutable_score',[m%bridge_score_mutable(query,reshape(y,[7,1]),w,.true.)])
   end if
  end select
 end subroutine
 real(dp)function fit_statistic(owner,a,yr,yi)result(value)
  class(*),intent(in)::owner
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp),allocatable::values(:)
  values=state(owner);value=values(4)+.001_dp*size(a,2)
 end function
 function targets(n)result(t)
  integer,intent(in)::n
  real(dp)::t(n)
  integer::i
  t=[(real(2*mod(i-1,2)-1,dp),i=1,n)]
 end function
 function stored(a,full)result(s)
  real(dp),intent(in)::a(:,:)
  logical,intent(in)::full
  type(csr_matrix)::s
  integer::i,j,k
  if(.not.full)then
   s=csr_from_dense(a);return
  end if
  s%n_rows=size(a,1);s%n_cols=size(a,2)
  allocate(s%indptr(s%n_rows+1),s%indices(s%n_rows*s%n_cols),s%data(s%n_rows*s%n_cols));k=1
  do i=1,s%n_rows
   s%indptr(i)=k
   do j=1,s%n_cols
    s%indices(k)=j;s%data(k)=a(i,j);k=k+1
   end do
  end do
  s%indptr(s%n_rows+1)=k
 end function
 subroutine emit(name,values)
  character(*),intent(in)::name
  real(dp),intent(in)::values(:)
  write(v,'(a,*(1x,es25.17e3))')name,values
 end subroutine
end program
