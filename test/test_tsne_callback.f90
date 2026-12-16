program test_tsne_callback
 use sklearn_common,only:dp,require
 use sklearn_tsne,only:tsne
 use sklearn_sparse,only:csr_from_dense,csr_from_arrays,csr_matrix
 use sklearn_pairwise_distances,only:pairwise_distances
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_composition,only:clone_model
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params,search_pairwise
 use sklearn_search,only:grid_search_cv
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_finite
 implicit none
 type(tsne)::model,reference
 type(csr_matrix)::wide
 type(pipeline)::pipe
 type(composition_matrix)::mapped
 type(parameter_set)::settings
 type(grid_search_cv)::search
 class(*),allocatable::copy
 real(dp)::x(18,3)
 real(dp),allocatable::z(:,:),expected(:,:),d(:,:)
 integer::i,method
 character(32)::guard
 call get_command_argument(1,guard)
 do i=1,18;x(i,:)=[sin(.31_dp*i)+.1_dp*i,cos(.17_dp*i),sin(.53_dp*i)];end do
 model%random_state=42;model%perplexity=2.5_dp;model%early_exaggeration=1;model%learning_rate=.1_dp
 model%min_grad_norm=1;model%max_iter=300;model%init='random';model%metric='precomputed';model%metric_function=>metric
 if(guard=='memory')then
  wide=csr_from_arrays(64,200000,[(i,i=1,65)],[(i,i=1,64)],[(1._dp,i=1,64)])
  z=model%fit_transform(wide);call require(all(shape(z)==[64,2]),'sparse t-SNE callback dimensions')
  print *,'t-SNE callable neighbors without dense feature table';stop
 end if
 if(guard=='negative'.or.guard=='nonfinite')then
  model%method='exact';model%metric_function=>bad_metric;call model%fit(x);error stop 'bad distance accepted'
 end if
 if(guard=='seed')then;model%random_state=-1;model%metric_function=>bad_metric;call model%fit(x);error stop 'bad seed accepted';end if
 call require(.not.search_pairwise(model),'t-SNE callable overrides stale precomputed metric')
 do method=1,2
  model%method='exact';if(method==2)model%method='barnes_hut'
  d=pairwise_distances(x,metric=metric);reference=model;nullify(reference%metric_function)
  expected=reference%fit_transform(d);z=model%fit_transform(x)
  call require(maxval(abs(z-expected))<1.e-9_dp,'t-SNE callable and precomputed fit')
  z=model%fit_transform(csr_from_dense(x));call require(maxval(abs(z-expected))<1.e-9_dp,'CSR callable t-SNE')
 end do
 call clone_model(model,copy)
 select type(copy)
 type is(tsne)
  call require(associated(copy%metric_function,metric).and..not.allocated(copy%embedding_).and.copy%n_features_in_==0,'t-SNE callback clone')
 end select
 allocate(settings%items(1));settings%items(1)%name='metric';settings%items(1)%value=param('precomputed')
 call set_search_params(model,settings);call require(.not.associated(model%metric_function).and.search_pairwise(model),'t-SNE text clears callback')
 settings%items(1)%value=param(metric);call set_search_params(model,settings)
 allocate(pipe%steps(1));pipe%steps(1)%name='tsne';allocate(pipe%steps(1)%model,source=model)
 if(guard=='weights')then;z=pipe%fit_transform(x,sample_weight=[(1._dp,i=1,18)]);error stop 'weights guard';end if
 mapped=pipe%fit_transform_mixed(csr_from_dense(x));z=mapped%to_dense()
 call require(maxval(abs(z-expected))<1.e-9_dp,'t-SNE callback pipeline CSR')
 if(guard=='transform')then;z=pipe%transform(x);error stop 'transform guard';end if
 allocate(search%estimator,source=pipe);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='tsne__metric';search%param_grid(1)%axes(1)%values=[param(metric),param('manhattan')]
 search%cv=3;search%scorer_func=>score;call search%fit(x)
 call require(size(search%cv_results_%params)==2,'t-SNE typed callback grid')
 model%init='pca';z=model%fit_transform(x)
 call require(all(ieee_is_finite(z)).and.all(shape(z)==[18,2]),'callable metric permits dense PCA with stale precomputed string')
 print *,'t-SNE dense/CSR callable metrics, clones, typed searches and pipelines PASS'
contains
 real(dp)function metric(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  integer::j
  v=0;do j=1,size(a);v=v+real(mod(j-1,3)+1,dp)*abs(a(j)-b(j));end do
 end function
 real(dp)function bad_metric(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  if(guard=='seed')error stop 'callback invoked before seed validation'
  v=-.5_dp;if(guard=='nonfinite')v=ieee_value(0._dp,ieee_quiet_nan)
 end function
 recursive real(dp)function objective(m)result(v)
  class(*),intent(in)::m
  v=-100
  select type(m)
  type is(tsne);v=-real(m%n_components,dp)
  type is(pipeline);v=objective(m%steps(size(m%steps))%model)
  end select
 end function
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=objective(model)
 end function
end program
