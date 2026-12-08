program test_decomposition_search
 use sklearn_common,only:dp,require
 use sklearn_decomposition
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_linear_model,only:ridge
 use sklearn_search,only:grid_search_cv
 implicit none
 class(*),allocatable::model,cloned
 type(pipeline)::graph
 type(feature_union)::combined
 type(column_transformer)::columns
 type(grid_search_cv)::search
 type(parameter_set)::settings
 type(nmf)::base
 type(ridge)::tail
 real(dp)::x(17,3),y(17)
 real(dp),allocatable::z(:,:)
 integer::kind,i
 do i=1,17
  x(i,:)=[1.2_dp+sin(real(i,dp)),1.2_dp+cos(.7_dp*i),1.2_dp+sin(.37_dp*i)]
  y(i)=2*x(i,1)-x(i,2)
 end do
 do kind=0,11
  select case(kind)
  case(0)
   block
    type(incremental_pca)::r
    r%n_components=2;r%batch_size=7;r%whiten=.true.
    allocate(model,source=r)
   end block
  case(1)
   block
    type(fast_ica)::r
    r%n_components=2;r%max_iter=1;r%w_init=reshape([1._dp,0._dp,0._dp,1._dp],[2,2])
    allocate(model,source=r)
   end block
  case(2)
   block
    type(factor_analysis)::r
    r%n_components=2;r%max_iter=1;r%noise_variance_init=[1.1_dp,1.2_dp,1.3_dp]
    allocate(model,source=r)
   end block
  case(3)
   block
    type(kernel_pca)::r
    r%n_components=2;r%kernel='rbf';r%gamma=.4_dp;r%fit_inverse_transform=.true.
    allocate(model,source=r)
   end block
  case(4)
   block
    type(nmf)::r
    r%n_components=2;r%max_iter=2;r%init='random';r%alpha_w=.001_dp
    allocate(model,source=r)
   end block
  case(5)
   block
    type(mini_batch_nmf)::r
    r%n_components=2;r%max_iter=2;r%batch_size=7;r%init='random';r%fresh_restarts=.true.
    allocate(model,source=r)
   end block
  case(6)
   block
    type(latent_dirichlet_allocation)::r
    r%n_components=2;r%max_iter=1;r%doc_topic_prior=.2_dp;r%topic_word_prior=.3_dp
    allocate(model,source=r)
   end block
  case(7)
   block
    type(sparse_pca)::r
    r%n_components=2;r%max_iter=1;r%alpha=.2_dp;r%method='cd'
    allocate(model,source=r)
   end block
  case(8)
   block
    type(mini_batch_sparse_pca)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%alpha=.2_dp;r%shuffle=.false.
    allocate(model,source=r)
   end block
  case(9)
   block
    type(dictionary_learning)::r
    r%n_components=2;r%max_iter=1;r%alpha=.2_dp;r%transform_algorithm='threshold';r%dict_init=x(:2,:);r%code_init=spread([.4_dp,.5_dp],1,17)
    allocate(model,source=r)
   end block
  case(10)
   block
    type(mini_batch_dictionary_learning)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%alpha=.2_dp;r%transform_algorithm='threshold';r%dict_init=x(:2,:)
    allocate(model,source=r)
   end block
  case(11)
   block
    type(sparse_coder)::r
    r%dictionary=x(:2,:);r%transform_algorithm='threshold';r%transform_alpha=.1_dp
    allocate(model,source=r)
   end block
  end select
  select type(model)
  type is(incremental_pca);z=model%fit_transform(x)
  type is(fast_ica);z=model%fit_transform(x)
  type is(factor_analysis);z=model%fit_transform(x)
  type is(kernel_pca);z=model%fit_transform(x)
  type is(nmf);z=model%fit_transform(x)
  type is(mini_batch_nmf);z=model%fit_transform(x)
  type is(latent_dirichlet_allocation);z=model%fit_transform(x)
  type is(sparse_pca);z=model%fit_transform(x)
  type is(mini_batch_sparse_pca);z=model%fit_transform(x)
  type is(dictionary_learning);z=model%fit_transform(x)
  type is(mini_batch_dictionary_learning);z=model%fit_transform(x)
  type is(sparse_coder);z=model%fit_transform(x)
  end select
  allocate(cloned,source=model);call reset_search_clone(cloned)
  select type(cloned)
  type is(incremental_pca)
   call require(.not.allocated(cloned%components_),'clone clears incremental_pca components')
   z=cloned%fit_transform(x)
  type is(fast_ica)
   call require(.not.allocated(cloned%components_),'clone clears fast_ica components')
   call require(allocated(cloned%w_init),'clone retains ICA initialization')
   z=cloned%fit_transform(x)
  type is(factor_analysis)
   call require(.not.allocated(cloned%components_),'clone clears factor_analysis components')
   call require(all(cloned%noise_variance_init==[1.1_dp,1.2_dp,1.3_dp]),'clone retains FA noise initialization')
   z=cloned%fit_transform(x)
  type is(kernel_pca)
   call require(.not.allocated(cloned%eigenvalues_).and.cloned%n_samples_fit_==0,'clone clears KernelPCA state')
   call require(cloned%fit_inverse_transform.and.cloned%gamma==.4_dp,'clone retains KernelPCA controls')
   z=cloned%fit_transform(x)
  type is(nmf)
   call require(.not.allocated(cloned%components_),'clone clears nmf components')
   z=cloned%fit_transform(x)
  type is(mini_batch_nmf)
   call require(.not.allocated(cloned%components_),'clone clears mini_batch_nmf components')
   z=cloned%fit_transform(x)
  type is(latent_dirichlet_allocation)
   call require(.not.allocated(cloned%components_),'clone clears latent_dirichlet_allocation components')
   z=cloned%fit_transform(x)
  type is(sparse_pca)
   call require(.not.allocated(cloned%components_),'clone clears sparse_pca components')
   z=cloned%fit_transform(x)
  type is(mini_batch_sparse_pca)
   call require(.not.allocated(cloned%components_),'clone clears mini_batch_sparse_pca components')
   z=cloned%fit_transform(x)
  type is(dictionary_learning)
   call require(.not.allocated(cloned%components_),'clone clears dictionary_learning components')
   call require(allocated(cloned%dict_init),'clone retains dictionary initialization')
   call require(allocated(cloned%code_init),'clone retains code initialization')
   z=cloned%fit_transform(x)
  type is(mini_batch_dictionary_learning)
   call require(.not.allocated(cloned%components_),'clone clears mini_batch_dictionary_learning components')
   call require(allocated(cloned%dict_init),'clone retains dictionary initialization')
   z=cloned%fit_transform(x)
  type is(sparse_coder)
   call require(allocated(cloned%dictionary),'clone retains SparseCoder constructor dictionary')
   z=cloned%fit_transform(x)
  end select
  deallocate(model,cloned)
 end do
 base%n_components=2;base%max_iter=2;base%init='random'
 allocate(combined%transformer_list(1));combined%transformer_list(1)%name='reduce'
 allocate(combined%transformer_list(1)%model,source=base)
 allocate(graph%steps(2));graph%steps(1)%name='features';graph%steps(2)%name='tail'
 allocate(graph%steps(1)%model,source=combined);allocate(graph%steps(2)%model,source=tail)
 call graph%fit(x,y);call require(graph%is_fitted(),'prototype is fitted')
 call reset_search_clone(graph);call require(.not.graph%is_fitted(),'search clone clears Pipeline fitted flag')
 allocate(settings%items(1));settings%items(1)%name='features__reduce__n_components';settings%items(1)%value=param(1)
 call set_search_params(graph,settings)
 allocate(search%estimator,source=graph);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='features__reduce__n_components';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
 search%cv=2;search%scoring='neg_mean_squared_error';call search%fit(x,y)
 call require(size(search%cv_results_%params)==2,'decomposition grid candidates')
 allocate(columns%transformers(1));columns%transformers(1)%name='reduce';columns%transformers(1)%columns=[3,1]
 allocate(columns%transformers(1)%model,source=base);z=columns%fit_transform(x);call reset_search_clone(columns)
 call require(.not.allocated(columns%transformers_).and.columns%n_features_in_==0,'clone clears fitted column branches')
 settings%items(1)%name='reduce__n_components';call set_search_params(columns,settings);z=columns%fit_transform(x)
 call require(size(z,2)==1,'nested column parameter route')
 block
  type(kernel_pca)::custom_kernel
  type(fast_ica)::custom_ica
  custom_kernel%kernel_function=>linear_kernel
  call reset_search_clone(custom_kernel)
  call require(associated(custom_kernel%kernel_function,linear_kernel),'clone retains kernel callback')
  settings%items(1)%name='kernel';settings%items(1)%value=param('rbf')
  call set_search_params(custom_kernel,settings)
  call require(.not.associated(custom_kernel%kernel_function),'kernel string replaces callback')
  custom_ica%contrast_proc=>contrast
  call reset_search_clone(custom_ica)
  call require(associated(custom_ica%contrast_proc,contrast),'clone retains contrast callback')
  settings%items(1)%name='fun';settings%items(1)%value=param('cube')
  call set_search_params(custom_ica,settings)
  call require(.not.associated(custom_ica%contrast_proc),'contrast string replaces callback')
 end block
 print *,'decomposition search native passed'
contains
 function linear_kernel(a,b)result(value)
  real(dp),intent(in)::a(:),b(:)
  real(dp)::value
  value=sum(a*b)
 end function
 subroutine contrast(a,g,gprime)
  real(dp),intent(in)::a(:,:)
  real(dp),intent(out)::g(:,:),gprime(:)
  g=tanh(a);gprime=sum(1-g*g,dim=2)/size(a,2)
 end subroutine
end program
