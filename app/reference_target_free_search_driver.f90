program reference_target_free_search_driver
 use sklearn_common,only:dp,require
 use sklearn_decomposition
 use sklearn_search,only:grid_search_cv,randomized_search_cv,halving_grid_search_cv,halving_random_search_cv,param,parameter_grid
 use sklearn_pipeline,only:pipeline,inverse_supported
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_feature_composition,only:feature_union,column_transformer,mixed_transform_model,score_samples_supported
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_frozen,only:frozen_estimator
 implicit none
 class(*),allocatable,target::prototype
 class(*),allocatable::graph
 class(grid_search_cv),allocatable::search
 type(pipeline)::chain,outer
 type(feature_union)::combined
 type(column_transformer)::columns
 type(standard_scaler)::scale
 type(frozen_estimator)::frozen
 type(composition_matrix)::mapped
 real(dp),allocatable::x(:,:),q(:,:),y(:),z(:,:),inverse(:,:),samples(:),dense(:,:)
 real(dp)::value
 character(:),allocatable::prefix,key
 integer::family,kind,layout,custom,with_y,seed,n,p,width,ios,number,i,j,nc
 logical::has_inverse,has_samples
 number=0
 do
  read(*,*,iostat=ios)family,kind,layout,custom,with_y,seed,n,p
  if(ios<0)exit
  call require(ios==0,'invalid target-free search request')
  allocate(x(n,p),q(3,p),y(n));read(*,*)x;read(*,*)q;y=1
  width=p;if(custom==1.and.layout==4)width=2
  select case(kind)
  case(0)
   block
    type(pca)::r
    r%n_components=2
    allocate(prototype,source=r)
   end block
  case(1)
   block
    type(factor_analysis)::r
    r%n_components=2;r%max_iter=4
    allocate(prototype,source=r)
   end block
  case(2)
   block
    type(latent_dirichlet_allocation)::r
    r%n_components=2;r%max_iter=4;r%batch_size=7;r%max_doc_update_iter=15
    allocate(prototype,source=r)
   end block
  case(3)
   block
    type(incremental_pca)::r
    r%n_components=2;r%batch_size=7
    allocate(prototype,source=r)
   end block
  case(4)
   block
    type(fast_ica)::r
    r%n_components=2;r%max_iter=1
    allocate(prototype,source=r)
   end block
  case(5)
   block
    type(kernel_pca)::r
    r%n_components=2;r%kernel='rbf';r%gamma=.4_dp;r%fit_inverse_transform=.true.
    allocate(prototype,source=r)
   end block
  case(6)
   block
    type(nmf)::r
    r%n_components=2;r%max_iter=1;r%init='random';r%tol=0
    allocate(prototype,source=r)
   end block
  case(7)
   block
    type(mini_batch_nmf)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%init='random';r%transform_max_iter=5;r%tol=0;r%max_no_improvement=-1
    allocate(prototype,source=r)
   end block
  case(8)
   block
    type(sparse_pca)::r
    r%n_components=2;r%max_iter=1;r%alpha=.2_dp
    allocate(prototype,source=r)
   end block
  case(9)
   block
    type(mini_batch_sparse_pca)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%alpha=.2_dp;r%tol=0;r%max_no_improvement=-1
    allocate(prototype,source=r)
   end block
  case(10)
   block
    type(dictionary_learning)::r
    r%n_components=2;r%max_iter=1;r%alpha=.2_dp;r%transform_algorithm='threshold';r%transform_alpha=.1_dp
    allocate(prototype,source=r)
   end block
  case(11)
   block
    type(mini_batch_dictionary_learning)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%alpha=.2_dp;r%transform_algorithm='threshold';r%transform_alpha=.1_dp;r%tol=0;r%max_no_improvement=-1
    allocate(prototype,source=r)
   end block
  case(12)
   block
    type(sparse_coder)::r
    allocate(r%dictionary(2,width));do j=1,width;do i=1,2;r%dictionary(i,j)=sin(real(i*3+j,dp))+.1_dp*i;end do;end do;r%transform_algorithm='threshold';r%transform_alpha=.1_dp;r%transform_n_nonzero_coefs=1
    allocate(prototype,source=r)
   end block
  case(13)
   block
    type(truncated_svd)::r
    r%n_components=2;r%algorithm='randomized'
    allocate(prototype,source=r)
   end block
  end select
  prefix=''
  select case(layout)
  case(0)
   allocate(graph,source=prototype)
  case(1,2)
   chain=pipeline();allocate(chain%steps(2));scale=standard_scaler();scale%with_mean=.false.
   chain%steps(1)%name='scale';allocate(chain%steps(1)%model,source=scale)
   chain%steps(2)%name='reduce';allocate(chain%steps(2)%model,source=prototype);prefix='reduce__'
   if(layout==1)then
    allocate(graph,source=chain)
   else
    outer=pipeline();allocate(outer%steps(1));outer%steps(1)%name='nested';allocate(outer%steps(1)%model,source=chain)
    allocate(graph,source=outer);prefix='nested__'//prefix
   end if
  case(3)
   if(custom==1)then
    combined=feature_union();allocate(combined%transformer_list(2));combined%transformer_list(1)%name='reduce'
    allocate(combined%transformer_list(1)%model,source=prototype);combined%transformer_list(1)%weight=1.3_dp
    combined%transformer_list(2)%name='raw';combined%transformer_list(2)%action='passthrough'
    combined%transformer_list(2)%weight=-.25_dp;allocate(graph,source=combined);prefix='reduce__'
   else
    columns=column_transformer();allocate(columns%transformers(1));columns%transformers(1)%name='scale'
    scale=standard_scaler();scale%with_mean=.false.;allocate(columns%transformers(1)%model,source=scale)
    columns%transformers(1)%columns=[4,2];columns%remainder%action='passthrough'
    chain=pipeline();allocate(chain%steps(2));chain%steps(1)%name='features';allocate(chain%steps(1)%model,source=columns)
    chain%steps(2)%name='reduce';allocate(chain%steps(2)%model,source=prototype)
    allocate(graph,source=chain);prefix='reduce__'
   end if
  case(4)
   columns=column_transformer();allocate(columns%transformers(1));columns%transformers(1)%name='reduce'
   columns%transformers(1)%columns=[4,2];allocate(columns%transformers(1)%model,source=prototype)
   columns%remainder%action='passthrough';allocate(graph,source=columns);prefix='reduce__'
  case(5)
   select type(prototype)
   type is(pca);call prototype%fit(x)
   type is(factor_analysis);call prototype%fit(x)
   type is(latent_dirichlet_allocation);call prototype%fit(x)
   end select
   call frozen%set_params(prototype);chain=pipeline();allocate(chain%steps(1));chain%steps(1)%name='frozen'
   allocate(chain%steps(1)%model,source=frozen);allocate(graph,source=chain)
  end select
  select case(family)
  case(0);allocate(grid_search_cv::search)
  case(1);allocate(randomized_search_cv::search)
  case(2);allocate(halving_grid_search_cv::search)
  case(3);allocate(halving_random_search_cv::search)
  end select
  allocate(search%estimator,source=graph);allocate(search%param_grid(1))
  if(layout==5)then
   allocate(search%param_grid(1)%axes(0))
  else
   allocate(search%param_grid(1)%axes(2));key='n_components';if(kind==12)key='transform_alpha'
   search%param_grid(1)%axes(1)%name=prefix//key
   if(kind==12)then
    search%param_grid(1)%axes(1)%values=[param(.1_dp),param(.7_dp)]
   else
    search%param_grid(1)%axes(1)%values=[param(1),param(2)]
   end if
   if(custom==1)then
    if(kind==12)then
     search%param_grid(1)%axes(2)%name=prefix//'split_sign';search%param_grid(1)%axes(2)%values=[param(.false.),param(.true.)]
    else
     search%param_grid(1)%axes(2)%name=prefix//'n_components';search%param_grid(1)%axes(2)%values=[param(1),param(2)]
     ! One axis avoids duplicate names; component count alone supplies two candidates.
     block
      type(parameter_grid)::single
      allocate(single%axes(1));single%axes(1)=search%param_grid(1)%axes(1);search%param_grid(1)=single
     end block
    end if
   else
    select case(kind)
    case(0)
     search%param_grid(1)%axes(2)%name=prefix//'whiten';search%param_grid(1)%axes(2)%values=[param(.false.),param(.true.)]
    case(1)
     search%param_grid(1)%axes(2)%name=prefix//'noise_variance_init'
     search%param_grid(1)%axes(2)%values=[param(spread(.5_dp,1,width)),param(spread(1.5_dp,1,width))]
    case(2)
     search%param_grid(1)%axes(2)%name=prefix//'learning_method';search%param_grid(1)%axes(2)%values=[param('batch'),param('online')]
    end select
   end if
  end if
  search%cv=3;search%return_train_score=.true.;if(custom==1)search%scorer_func=>energy
  select type(search)
  class is(randomized_search_cv);search%n_iter=3;search%random_state=seed
  class is(halving_grid_search_cv)
   search%factor=2;search%min_resources=16;search%max_resources=48;search%random_state=seed
   select type(search)
   type is(halving_random_search_cv);search%n_candidates=4;if(custom==1)search%n_candidates=2;if(layout==5)search%n_candidates=1
   end select
  end select
  if(with_y==1)then
   call search%fit(x,y);value=search%score(q,[0._dp])
  else
   call search%fit(x);value=search%score(q)
  end if
  mapped=search%transform_mixed(q);z=mapped%to_dense()
  if(.not.mapped%is_sparse())then
   dense=search%transform(q);call require(all(dense==z),'search dense/mixed transformation agreement')
  end if
  has_inverse=inverse_supported(search%best_estimator_);has_samples=score_samples_supported(search%best_estimator_)
  if(has_inverse)inverse=search%inverse_transform(z)
  if(has_samples)samples=search%score_samples(q)
  number=number+1;print '(a,i0)','CASE ',number
  nc=size(search%cv_results_%params);print *,nc,search%best_index_,search%best_score_,value,size(z,2),merge(1,0,mapped%is_sparse()),merge(1,0,has_inverse),merge(1,0,has_samples)
  print *,search%cv_results_%split_test_score;print *,search%cv_results_%split_train_score
  print *,search%cv_results_%mean_test_score;print *,search%cv_results_%rank_test_score
  print *,z
  if(has_inverse)then
   print *,inverse;deallocate(inverse)
  else
   print *
  end if
  if(has_samples)then
   print *,samples;deallocate(samples)
  else
   print *
  end if
  select type(search)
  class is(halving_grid_search_cv)
   print *,search%n_iterations_;print *,search%n_resources_;print *,search%n_candidates_
  class default
   print *,0;print *;print *
  end select
  deallocate(search,graph,prototype,x,q,y)
 end do
contains
 function energy(estimator,features,yr,yi)result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::features(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp)::value
  type(composition_matrix)::output
  real(dp),allocatable::dense(:,:)
  call require(present(yr).eqv.(with_y==1),'scorer target-presence forwarding')
  call require(.not.present(yi),'target-free estimator is not a classifier')
  output=mixed_transform_model(estimator,features);dense=output%to_dense()
  value=-sum(dense*dense)/size(features,1)
 end function
end program
