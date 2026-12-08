program reference_remaining_decomposition_composition_driver
 use sklearn_common,only:dp,require
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_decomposition,only:incremental_pca,nmf,mini_batch_nmf,latent_dirichlet_allocation, &
  sparse_pca,mini_batch_sparse_pca,dictionary_learning,mini_batch_dictionary_learning,sparse_coder
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_linear_model,only:ridge
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(pipeline)::model,prefix
 type(column_transformer)::column
 type(feature_union)::combined
 type(standard_scaler)::scale
 type(ridge)::tail
 type(csr_matrix)::sparse,qsparse
 type(composition_matrix)::fit,train,query
 type(feature_string),allocatable::names(:)
 class(*),allocatable::reducer
 real(dp),allocatable::x(:,:),q(:,:),y(:,:),weights(:),pred(:,:),inverse(:,:)
 integer::n,p,scenario,kind,variant,limit,k,storage,weighted,ios,number,i,j,width,actual
 logical::can_inverse
 number=0
 do
  read(*,*,iostat=ios)n,p,scenario,kind,variant,limit,k,storage,weighted
  if(ios<0)exit
  call require(ios==0,'invalid decomposition composition request')
  allocate(x(n,p),q(3,p),y(n,2),weights(n));read(*,*)x;read(*,*)q;read(*,*)y;read(*,*)weights
  if(storage==1)then
   sparse=csr_from_dense(x);qsparse=csr_from_dense(q)
  end if
  width=p;if(scenario>=3)width=2
  select case(kind)
  case(0)
   block
    type(incremental_pca)::r
    r%n_components=k;r%batch_size=7;if(variant>=2)r%batch_size=n
    r%whiten=mod(variant,2)==1
    allocate(reducer,source=r)
   end block
  case(1)
   block
    type(nmf)::r
    r%n_components=k;r%max_iter=limit;r%init='random';r%tol=1.e-4_dp
    if(mod(variant,2)==1)r%solver='cd'
    if(variant==2)r%beta_loss=1
    if(variant==3)r%init='nndsvda'
    allocate(reducer,source=r)
   end block
  case(2)
   block
    type(mini_batch_nmf)::r
    r%n_components=k;r%max_iter=limit;r%init='random';r%batch_size=7;r%tol=0;r%max_no_improvement=-1
    r%transform_max_iter=5;r%fresh_restarts_max_iter=3;r%fresh_restarts=variant>=2
    if(mod(variant,2)==1)r%beta_loss=1
    allocate(reducer,source=r)
   end block
  case(3)
   block
    type(latent_dirichlet_allocation)::r
    r%n_components=k;r%max_iter=limit;r%batch_size=7;r%max_doc_update_iter=15
    if(mod(variant,2)==1)r%learning_method='online'
    if(variant>=2)then
     r%doc_topic_prior=.2_dp;r%topic_word_prior=.3_dp
    end if
    allocate(reducer,source=r)
   end block
  case(4)
   block
    type(sparse_pca)::r
    r%n_components=k;r%max_iter=limit;r%alpha=.2_dp;r%ridge_alpha=.03_dp
    if(mod(variant,2)==1)r%method='cd'
    if(variant>=2)r%alpha=.7_dp
    allocate(reducer,source=r)
   end block
  case(5)
   block
    type(mini_batch_sparse_pca)::r
    r%n_components=k;r%max_iter=limit;r%alpha=.2_dp;r%ridge_alpha=.03_dp;r%batch_size=7
    r%tol=0;r%max_no_improvement=-1;r%shuffle=variant<2
    if(mod(variant,2)==1)r%method='cd'
    allocate(reducer,source=r)
   end block
  case(6)
   block
    type(dictionary_learning)::r
    r%n_components=k;r%max_iter=limit;r%alpha=.2_dp;r%transform_alpha=.1_dp
    r%transform_algorithm='threshold';if(variant>=2)r%transform_algorithm='lasso_cd'
    if(mod(variant,2)==1)r%fit_algorithm='cd'
    allocate(reducer,source=r)
   end block
  case(7)
   block
    type(mini_batch_dictionary_learning)::r
    r%n_components=k;r%max_iter=limit;r%alpha=.2_dp;r%transform_alpha=.1_dp;r%batch_size=7
    r%tol=0;r%max_no_improvement=-1;r%shuffle=.true.
    r%transform_algorithm='threshold';if(variant>=2)r%transform_algorithm='lasso_cd'
    if(mod(variant,2)==1)r%fit_algorithm='cd'
    allocate(reducer,source=r)
   end block
  case(8)
   block
    type(sparse_coder)::r
    allocate(r%dictionary(k,width))
    do j=1,width
     do i=1,k
      r%dictionary(i,j)=sin(real(i*3+j,dp))+.1_dp*i
     end do
    end do
    r%transform_alpha=.1_dp;r%transform_n_nonzero_coefs=1
    r%transform_algorithm='threshold';if(mod(variant,2)==1)r%transform_algorithm='lasso_cd'
    r%split_sign=variant>=2
    allocate(reducer,source=r)
   end block
  end select
  tail=ridge();tail%alpha=.3_dp;can_inverse=.false.
  select case(scenario)
  case(0,1)
   model=pipeline();allocate(model%steps(2+scenario));scale=standard_scaler();scale%with_mean=.false.
   model%steps(1)%name='scale';allocate(model%steps(1)%model,source=scale)
   model%steps(2)%name='reduce';allocate(model%steps(2)%model,source=reducer)
   if(scenario==1)then
    model%steps(3)%name='tail';allocate(model%steps(3)%model,source=tail)
    if(storage==0)then
     if(weighted==1)then
      call model%fit(x,y,sample_weight=weights)
     else
      call model%fit(x,y)
     end if
     pred=model%predict_matrix(q)
    else
     if(weighted==1)then
      call model%fit(sparse,y,sample_weight=weights)
     else
      call model%fit(sparse,y)
     end if
     pred=model%predict_matrix(qsparse)
    end if
    prefix=model%slice(1,2)
    if(storage==0)then
     fit=prefix%transform_mixed(x)
    else
     fit=prefix%transform_mixed(sparse)
    end if
   else
    if(storage==0)then
     fit=model%fit_transform_mixed(x)
    else
     fit=model%fit_transform_mixed(sparse)
    end if
    prefix=model
   end if
   if(storage==0)then
    train=prefix%transform_mixed(x);query=prefix%transform_mixed(q)
   else
    train=prefix%transform_mixed(sparse);query=prefix%transform_mixed(qsparse)
   end if
   names=prefix%get_feature_names_out();can_inverse=scenario==0.and.prefix%can_inverse()
   if(can_inverse)inverse=prefix%inverse_transform(query%to_dense())
  case(2)
   combined=feature_union();allocate(combined%transformer_list(2))
   combined%transformer_list(1)%name='reduce';combined%transformer_list(1)%weight=1.3_dp
   allocate(combined%transformer_list(1)%model,source=reducer)
   combined%transformer_list(2)%name='raw';combined%transformer_list(2)%action='passthrough'
   combined%transformer_list(2)%weight=-.25_dp
   if(storage==0)then
    fit=combined%fit_transform_mixed(x);train=combined%transform_mixed(x);query=combined%transform_mixed(q)
   else
    fit=combined%fit_transform_mixed(sparse);train=combined%transform_mixed(sparse);query=combined%transform_mixed(qsparse)
   end if
   names=combined%get_feature_names_out()
  case(3,4)
   column=column_transformer();allocate(column%transformers(1));column%transformers(1)%name='reduce'
   column%transformers(1)%columns=[3,1];allocate(column%transformers(1)%model,source=reducer)
   column%remainder%action='passthrough'
   if(scenario==3)then
    if(storage==0)then
     fit=column%fit_transform_mixed(x);train=column%transform_mixed(x);query=column%transform_mixed(q)
    else
     fit=column%fit_transform_mixed(sparse);train=column%transform_mixed(sparse);query=column%transform_mixed(qsparse)
    end if
    names=column%get_feature_names_out()
   else
    model=pipeline();allocate(model%steps(2));model%steps(1)%name='columns';allocate(model%steps(1)%model,source=column)
    model%steps(2)%name='tail';allocate(model%steps(2)%model,source=tail)
    if(storage==0)then
     if(weighted==1)then
      call model%fit(x,y,sample_weight=weights)
     else
      call model%fit(x,y)
     end if
     pred=model%predict_matrix(q)
    else
     if(weighted==1)then
      call model%fit(sparse,y,sample_weight=weights)
     else
      call model%fit(sparse,y)
     end if
     pred=model%predict_matrix(qsparse)
    end if
    prefix=model%slice(1,1)
    if(storage==0)then
     fit=prefix%transform_mixed(x);query=prefix%transform_mixed(q)
    else
     fit=prefix%transform_mixed(sparse);query=prefix%transform_mixed(qsparse)
    end if
    train=fit;names=prefix%get_feature_names_out()
   end if
  end select
  number=number+1;print '(a,i0)','CASE ',number
  print *,fit%n_cols(),query%n_cols(),size(names),merge(1,0,fit%is_sparse()),merge(1,0,query%is_sparse()),merge(1,0,can_inverse)
  print *,fit%to_dense();print *,train%to_dense();print *,query%to_dense()
  do i=1,size(names)
   print '(a)',names(i)%text
  end do
  if(allocated(pred))then
   print *,pred;deallocate(pred)
  else
   print *
  end if
  if(allocated(inverse))then
   print *,inverse;deallocate(inverse)
  else
   print *
  end if
  deallocate(x,q,y,weights,reducer)
 end do
end program
