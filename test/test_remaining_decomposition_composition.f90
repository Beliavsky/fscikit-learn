program test_remaining_decomposition_composition
 use sklearn_common,only:require
 use sklearn,only:dp,pipeline,feature_union,column_transformer, &
  incremental_pca,nmf,mini_batch_nmf,latent_dirichlet_allocation,sparse_pca, &
  mini_batch_sparse_pca,dictionary_learning,mini_batch_dictionary_learning,sparse_coder,ridge
 use sklearn_feature_extraction,only:feature_string
 implicit none
 type(pipeline)::model,prefix
 type(feature_union)::combined
 type(column_transformer)::columns
 type(ridge)::tail
 type(feature_string),allocatable::names(:)
 class(*),allocatable::reducer,direct
 real(dp)::x(17,3),y(17)
 real(dp),allocatable::fit(:,:),query(:,:),z(:,:),prediction(:)
 integer::i,kind
 do i=1,17
  x(i,:)=[1.2_dp+sin(real(i,dp)),1.2_dp+cos(.7_dp*i),1.2_dp+sin(.37_dp*i)]
  y(i)=2*x(i,1)-x(i,2)
 end do
 do kind=0,8
  select case(kind)
  case(0)
   block
    type(incremental_pca)::r
    r%n_components=2;r%batch_size=7
    allocate(reducer,source=r)
   end block
  case(1)
   block
    type(nmf)::r
    r%n_components=2;r%max_iter=3;r%init='random'
    allocate(reducer,source=r)
   end block
  case(2)
   block
    type(mini_batch_nmf)::r
    r%n_components=2;r%max_iter=3;r%batch_size=7;r%init='random'
    allocate(reducer,source=r)
   end block
  case(3)
   block
    type(latent_dirichlet_allocation)::r
    r%n_components=2;r%max_iter=2
    allocate(reducer,source=r)
   end block
  case(4)
   block
    type(sparse_pca)::r
    r%n_components=2;r%max_iter=2
    allocate(reducer,source=r)
   end block
  case(5)
   block
    type(mini_batch_sparse_pca)::r
    r%n_components=2;r%max_iter=2;r%batch_size=7
    allocate(reducer,source=r)
   end block
  case(6)
   block
    type(dictionary_learning)::r
    r%n_components=2;r%max_iter=2;r%transform_n_nonzero_coefs=1
    allocate(reducer,source=r)
   end block
  case(7)
   block
    type(mini_batch_dictionary_learning)::r
    r%n_components=2;r%max_iter=2;r%batch_size=7;r%transform_n_nonzero_coefs=1
    allocate(reducer,source=r)
   end block
  case(8)
   block
    type(sparse_coder)::r
    r%dictionary=reshape([1._dp,0._dp,0._dp,1._dp,.2_dp,.3_dp],[2,3]);r%transform_n_nonzero_coefs=1
    allocate(reducer,source=r)
   end block
  end select
  allocate(direct,source=reducer)
  select type(direct)
  type is(incremental_pca)
   fit=direct%fit_transform(x);query=direct%transform(x)
  type is(nmf)
   fit=direct%fit_transform(x);query=direct%transform(x)
  type is(mini_batch_nmf)
   fit=direct%fit_transform(x);query=direct%transform(x)
  type is(latent_dirichlet_allocation)
   fit=direct%fit_transform(x);query=direct%transform(x)
  type is(sparse_pca)
   fit=direct%fit_transform(x);query=direct%transform(x)
  type is(mini_batch_sparse_pca)
   fit=direct%fit_transform(x);query=direct%transform(x)
  type is(dictionary_learning)
   fit=direct%fit_transform(x);query=direct%transform(x)
  type is(mini_batch_dictionary_learning)
   fit=direct%fit_transform(x);query=direct%transform(x)
  type is(sparse_coder)
   fit=direct%fit_transform(x);query=direct%transform(x)
  end select
  model=pipeline();allocate(model%steps(2));model%steps(1)%name='reduce';model%steps(2)%name='tail'
  allocate(model%steps(1)%model,source=reducer);tail=ridge();tail%alpha=.3_dp
  allocate(model%steps(2)%model,source=tail);call model%fit(x,y)
  call tail%fit(fit,y);prediction=tail%predict(query)
  call require(maxval(abs(model%predict(x)-prediction))<1.e-9_dp,'remaining decomposition Pipeline training shortcut')
  prefix=model%slice(1,1);z=prefix%transform(x);names=prefix%get_feature_names_out()
  call require(maxval(abs(z-query))<1.e-10_dp.and.size(names)==2,'remaining decomposition transform/names')
  combined=feature_union();allocate(combined%transformer_list(1));combined%transformer_list(1)%name='reduce'
  combined%transformer_list(1)%weight=1.3_dp;allocate(combined%transformer_list(1)%model,source=reducer)
  z=combined%fit_transform(x);call require(maxval(abs(z-1.3_dp*fit))<1.e-10_dp,'remaining decomposition union shortcut')
  columns=column_transformer();allocate(columns%transformers(1));columns%transformers(1)%name='reduce'
  columns%transformers(1)%columns=[1,2,3];allocate(columns%transformers(1)%model,source=reducer)
  z=columns%fit_transform(x);call require(maxval(abs(z-fit))<1.e-10_dp,'remaining decomposition column shortcut')
  deallocate(reducer,direct)
 end do
 print *,'remaining decomposition composition native passed'
end program
