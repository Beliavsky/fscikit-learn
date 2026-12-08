program decomposition_search_invalid_driver
 use sklearn_common,only:dp,require
 use sklearn_decomposition
 use sklearn_search_adapters,only:set_search_params
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_feature_composition,only:feature_union,column_transformer
 implicit none
 class(*),allocatable::model
 type(parameter_set)::settings
 type(feature_union)::combined
 type(column_transformer)::columns
 real(dp)::x(17,3)
 real(dp),allocatable::z(:,:)
 integer::kind,mode,n,p,i,j
 character(24)::arg
 call get_command_argument(1,arg);read(arg,*)kind
 call get_command_argument(2,arg);read(arg,*)mode
 n=17;p=3;x=1
  select case(kind)
  case(0)
   block
    type(incremental_pca)::r
    r%n_components=2;r%batch_size=7
    allocate(model,source=r)
   end block
  case(1)
   block
    type(fast_ica)::r
    r%n_components=2;r%max_iter=1
    allocate(model,source=r)
   end block
  case(2)
   block
    type(factor_analysis)::r
    r%n_components=2;r%max_iter=1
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
    r%n_components=2;r%max_iter=1;r%init='random';r%tol=0
    allocate(model,source=r)
   end block
  case(5)
   block
    type(mini_batch_nmf)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%init='random';r%transform_max_iter=5;r%tol=0;r%max_no_improvement=-1
    allocate(model,source=r)
   end block
  case(6)
   block
    type(latent_dirichlet_allocation)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%max_doc_update_iter=15
    allocate(model,source=r)
   end block
  case(7)
   block
    type(sparse_pca)::r
    r%n_components=2;r%max_iter=1;r%alpha=.2_dp
    allocate(model,source=r)
   end block
  case(8)
   block
    type(mini_batch_sparse_pca)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%alpha=.2_dp;r%tol=0;r%max_no_improvement=-1
    allocate(model,source=r)
   end block
  case(9)
   block
    type(dictionary_learning)::r
    r%n_components=2;r%max_iter=1;r%alpha=.2_dp;r%transform_algorithm='threshold';r%transform_alpha=.1_dp
    allocate(model,source=r)
   end block
  case(10)
   block
    type(mini_batch_dictionary_learning)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%alpha=.2_dp;r%transform_algorithm='threshold';r%transform_alpha=.1_dp;r%tol=0;r%max_no_improvement=-1
    allocate(model,source=r)
   end block
  case(11)
   block
    type(sparse_coder)::r
    allocate(r%dictionary(2,p));do j=1,p;do i=1,2;r%dictionary(i,j)=sin(real(i*3+j,dp))+.1_dp*i;end do;end do;r%transform_algorithm='threshold';r%transform_alpha=.1_dp;r%transform_n_nonzero_coefs=1
    allocate(model,source=r)
   end block
  end select
 allocate(settings%items(1));settings%items(1)%name='unsupported_parameter';settings%items(1)%value=param(1)
 select case(mode)
 case(1);settings%items(1)%name='whiten';settings%items(1)%value=param(.true.)
 case(2);settings%items(1)%name='beta_loss';settings%items(1)%value=param('not-a-loss')
 case(3);settings%items(1)%name='iterated_power';settings%items(1)%value=param('not-auto')
 case(4);settings%items(1)%name='solver';settings%items(1)%value=param('cd       invalid suffix')
 case(5)
  settings%items(1)%name='missing__n_components'
  call set_search_params(combined,settings);stop
 case(6)
  settings%items(1)%name='missing__n_components'
  call set_search_params(columns,settings);stop
 case(7)
  allocate(combined%transformer_list(1));combined%transformer_list(1)%name='reduce'
  combined%transformer_list(1)%action='passthrough'
  settings%items(1)%name='reduce__n_components';call set_search_params(combined,settings);stop
 case(8)
  columns%remainder%action='drop';settings%items(1)%name='remainder__n_components'
  call set_search_params(columns,settings);stop
 case(9);settings%items(1)%name='whiten';settings%items(1)%value=param('none')
 case(10);settings%items(1)%name='init';settings%items(1)%value=param('auto')
 case(11);settings%items(1)%name='n_components';settings%items(1)%value=param(0)
 case(12);settings%items(1)%name='n_components';settings%items(1)%value=param(-1)
 case(13);settings%items(1)%name='gamma';settings%items(1)%value=param(-1._dp)
 case(14);settings%items(1)%name='alpha_H';settings%items(1)%value=param(-1._dp)
 case(15);settings%items(1)%name='iterated_power';settings%items(1)%value=param(-1)
 case(16);settings%items(1)%name='batch_size';settings%items(1)%value=param(0)
 case(17);settings%items(1)%name='max_iter';settings%items(1)%value=param(0)
 case(18);settings%items(1)%name='max_no_improvement';settings%items(1)%value=param(-1)
 case(19);settings%items(1)%name='transform_alpha';settings%items(1)%value=param(-1._dp)
 end select
 call set_search_params(model,settings)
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
 print *,'unexpected accepted invalid parameter'
end program
