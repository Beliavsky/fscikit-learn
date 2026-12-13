program reference_named_cluster_labels_driver
 use sklearn_common,only:dp
 use sklearn_named_metrics,only:named_clustering_score
 use sklearn_scorers,only:named_scorer,get_scorer
 use sklearn_feature_extraction,only:feature_string
 use sklearn_cluster,only:kmeans
 use sklearn_linear_model,only:ridge
 use sklearn_dummy,only:dummy_regressor
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_sequential_selection,only:sequential_feature_selector
 use sklearn_recursive_selection,only:rfecv
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param
 use sklearn_model_selection,only:kfold
 use sklearn_sparse,only:csr_from_dense
 use sklearn_csc,only:csc_from_csr
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 character(64),parameter::names(9)=[character(64)::'adjusted_mutual_info_score','adjusted_rand_score','completeness_score','fowlkes_mallows_score','homogeneity_score','mutual_info_score','normalized_mutual_info_score','rand_score','v_measure_score']
 type(kmeans)::cluster
 type(ridge)::reg
 type(dummy_regressor)::dummy
 type(pipeline)::chain
 type(standard_scaler)::scaler
 type(iterative_imputer)::imputer
 type(sequential_feature_selector)::select
 type(rfecv)::recursive
 type(grid_search_cv)::search
 type(kfold)::splitter
 type(named_scorer)::scorer
 class(*),allocatable::model
 real(dp)::x(36,5),y(36),value,w(12),a(12)
 real(dp),allocatable::cv_weight(:)
 integer::base(12)=[0,0,1,1,2,2,0,1,2,0,1,2],pred(12)=[0,1,1,1,2,2,0,2,2,1,0,2]
 integer::mode,dtype,metric,kind,storage,seed,n,i,j,u
 integer(int64)::large(12)
 real(real32)::single(12)
 logical::truth(12)
 character(16)::text(12)
 type(feature_string)::long_text(12)
 logical,allocatable::mask(:)
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)mode,dtype,metric,kind,storage,seed;close(u)
 do i=1,36
  do j=1,5
   x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp)
  end do
 end do
 y=.125_dp+.5_dp*merge(1._dp,0._dp,x(:,2)>0)+merge(1._dp,0._dp,x(:,4)>0)
 if(dtype==2)y=1.e100_dp*(1+y)
 if(mode<0)then
  a=real(base,dp);w=1
  select case(mode)
  case(-1);value=named_clustering_score(trim(names(metric+1)),a,real(pred,dp),w)
  case(-2);value=named_clustering_score('unknown',a,real(pred,dp))
  case(-3);a(1)=ieee_value(0._dp,ieee_quiet_nan);value=named_clustering_score(trim(names(metric+1)),a,real(pred,dp))
  case(-4);value=named_clustering_score(trim(names(metric+1)),reshape(a,[12,1]),real(pred,dp))
  end select
  error stop 'invalid clustering scorer input was accepted'
 endif
 cluster%n_clusters=4;cluster%n_init=1;cluster%max_iter=30;cluster%random_state=seed
 reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0
 imputer%sample_posterior=.true.;imputer%random_state=seed
 if(kind==1.or.kind==3)then
  allocate(chain%steps(2));chain%steps(1)%name='prefix';chain%steps(2)%name='tail'
  if(kind==1)then
   scaler%with_mean=.false.;allocate(chain%steps(1)%model,source=scaler);allocate(chain%steps(2)%model,source=cluster)
  else
   do i=1,36
    if(mod(i,4)==0)x(i,1)=-99
    if(mod(i,5)==0)x(i,3)=-99
   end do
   allocate(chain%steps(1)%model,source=imputer);allocate(chain%steps(2)%model,source=reg)
  endif
  allocate(model,source=chain)
 else if(kind==0)then
  allocate(model,source=cluster)
 else if(kind==2)then
  allocate(model,source=reg)
 else
  allocate(model,source=dummy)
 endif
 scorer=get_scorer(trim(names(metric+1)))
 if(mode<=1)then
  if(mode==1)then
   select type(model)
   type is(kmeans);call model%fit(x)
   type is(ridge);call model%fit(x,y)
   type is(dummy_regressor);call model%fit(x,y)
   type is(pipeline);call model%fit(x)
   end select
  endif
  n=12;if(storage==1)n=0
  a=.125_dp+.75_dp*base;large=2_int64**60+int(base,int64)
  single=.125_real32+.25_real32*base;truth=mod(base,2)==0
  do i=1,12
   text(i)='label-'//achar(iachar('a')+base(i));long_text(i)%text=repeat('long-label-',24)//trim(text(i))
  enddo
  select case(dtype)
  case(0);value=evaluate(base(:n))
  case(1);value=evaluate(a(:n))
  case(2);a=1.e100_dp*(1+base);value=evaluate(a(:n))
  case(3);value=evaluate(large(:n))
  case(4);value=evaluate(truth(:n))
  case(5);value=evaluate(text(:n))
  case(6);value=evaluate(long_text(:n))
  case(7);value=evaluate(single(:n))
  end select
  write(*,'(*(es25.16e3,1x))')value
 else if(mode==2)then
  select%n_features_to_select=2;select%cv=3;select%scoring=trim(names(metric+1));allocate(select%estimator,source=model)
  if(dtype==9)cv_weight=[(1._dp+.1_dp*mod(i,7),i=1,36)]
  if(dtype==8)then
   call select%fit(x,reshape(y,[36,1]))
  else if(storage==0)then
   call select%fit(x,y,cv_sample_weight=cv_weight)
  else if(storage==1)then
   call select%fit(csr_from_dense(x),y,cv_sample_weight=cv_weight)
  else
   call select%fit(csc_from_csr(csr_from_dense(x)),y,cv_sample_weight=cv_weight)
  endif
  mask=select%get_support();write(*,'(*(i0,1x))')merge(1,0,mask),select%get_support_indices()-1
 else if(mode==3)then
  recursive%cv=3;recursive%scoring=trim(names(metric+1))
  if(storage==0)then
   call recursive%fit(x,y,reg)
  else if(storage==1)then
   call recursive%fit(csr_from_dense(x),y,reg)
  else
   call recursive%fit(csc_from_csr(csr_from_dense(x)),y,reg)
  endif
  write(*,'(*(i0,1x))')recursive%n_features_,merge(1,0,recursive%support_),recursive%ranking_,recursive%cv_results_%n_features
  write(*,'(*(es25.16e3,1x))')recursive%cv_results_%split_test_score,recursive%cv_results_%mean_test_score,recursive%cv_results_%std_test_score
 else if(mode==4)then
  allocate(search%estimator,source=model);search%cv=3;search%scoring=trim(names(metric+1));search%return_train_score=.true.
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  if(kind<=1)then
   search%param_grid(1)%axes(1)%name='n_clusters';if(kind==1)search%param_grid(1)%axes(1)%name='tail__n_clusters'
   search%param_grid(1)%axes(1)%values=[param(2),param(4)]
  else
   search%param_grid(1)%axes(1)%name='alpha';if(kind==3)search%param_grid(1)%axes(1)%name='tail__alpha'
   search%param_grid(1)%axes(1)%values=[param(.25_dp),param(1._dp)]
  endif
  call search%fit(x,y)
  write(*,'(*(es25.16e3,1x))')search%cv_results_%split_test_score,search%cv_results_%mean_test_score,search%cv_results_%std_test_score,real(search%cv_results_%rank_test_score,dp),search%cv_results_%split_train_score,real(search%best_index_-1,dp),search%best_score_
  value=search%score_mutable(x(:12,:),y(:12));write(*,'(*(es25.16e3,1x))')value
 endif
contains
 function evaluate(labels)result(score)
  class(*),intent(in)::labels(:)
  real(dp)::score
  if(mode==0)then
   score=named_clustering_score(trim(names(metric+1)),labels,real(pred(:n),dp))
  else
   select type(labels)
   type is(integer);score=scorer%score(model,x(:n,:),labels)
   type is(integer(int64));score=scorer%score(model,x(:n,:),labels)
   type is(real(dp));score=scorer%score(model,x(:n,:),labels)
   type is(real(real32));score=scorer%score(model,x(:n,:),labels)
   type is(logical);score=scorer%score(model,x(:n,:),labels)
   type is(character(*));score=scorer%score(model,x(:n,:),labels)
   type is(feature_string);score=scorer%score(model,x(:n,:),labels)
   end select
  endif
 end function
end program
