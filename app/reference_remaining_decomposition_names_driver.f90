program reference_remaining_decomposition_names_driver
 use sklearn_common,only:dp
 use sklearn_pipeline,only:pipeline
 use sklearn_decomposition,only:incremental_pca,nmf,mini_batch_nmf,latent_dirichlet_allocation, &
  sparse_pca,mini_batch_sparse_pca,dictionary_learning,mini_batch_dictionary_learning,sparse_coder, &
  pca,truncated_svd,factor_analysis,fast_ica,kernel_pca
 implicit none
 type(pipeline)::model
 type(sparse_coder)::split
 class(*),allocatable::reducer
 real(dp)::x(17,3)
 real(dp),allocatable::z(:,:)
 character(:),allocatable::names(:)
 character(16)::arg
 integer::kind,mode,i,j,k,width,n,variant,limit
 call get_command_argument(1,arg);read(arg,*)kind
 call get_command_argument(2,arg);read(arg,*)mode
 n=17;k=2;width=3;variant=0;limit=1
 if(mode==3)width=4
 do i=1,17
  x(i,:)=[1.2_dp+sin(real(i,dp)),1.2_dp+cos(.7_dp*i),1.2_dp+sin(.37_dp*i)]
 end do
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
  case(9)
   block
    type(pca)::r
    r%n_components=2
    allocate(reducer,source=r)
   end block
  case(10)
   block
    type(truncated_svd)::r
    r%n_components=2
    allocate(reducer,source=r)
   end block
  case(11)
   block
    type(factor_analysis)::r
    r%n_components=2;r%max_iter=1
    allocate(reducer,source=r)
   end block
  case(12)
   block
    type(fast_ica)::r
    r%n_components=2;r%max_iter=1
    allocate(reducer,source=r)
   end block
  case(13)
   block
    type(kernel_pca)::r
    r%n_components=2
    allocate(reducer,source=r)
   end block
  end select
 if(mode==3)then
  split%dictionary=reshape([1._dp,-.4_dp,-1._dp,.1_dp,.2_dp,1._dp],[2,3])
  split%split_sign=.true.;split%transform_algorithm='threshold';split%transform_alpha=.1_dp
  allocate(model%steps(2));model%steps(1)%name='split';model%steps(2)%name='reduce'
  allocate(model%steps(1)%model,source=split);allocate(model%steps(2)%model,source=reducer)
  z=model%fit_transform(x);block
   use sklearn_feature_extraction,only:feature_string
   type(feature_string),allocatable::output(:)
   output=model%get_feature_names_out()
   print *,'unexpected chained names accepted',size(output)
  end block
  stop
 end if
 select type(reducer)
 type is(incremental_pca)
  if(mode/=0)z=reducer%fit_transform(x)
  if(mode==2)then
   names=reducer%get_feature_names_out(['a','b'])
  else
   names=reducer%get_feature_names_out(['a','b','c'])
  end if
 type is(nmf)
  if(mode/=0)z=reducer%fit_transform(x)
  if(mode==2)then
   names=reducer%get_feature_names_out(['a','b'])
  else
   names=reducer%get_feature_names_out(['a','b','c'])
  end if
 type is(mini_batch_nmf)
  if(mode/=0)z=reducer%fit_transform(x)
  if(mode==2)then
   names=reducer%get_feature_names_out(['a','b'])
  else
   names=reducer%get_feature_names_out(['a','b','c'])
  end if
 type is(latent_dirichlet_allocation)
  if(mode/=0)z=reducer%fit_transform(x)
  if(mode==2)then
   names=reducer%get_feature_names_out(['a','b'])
  else
   names=reducer%get_feature_names_out(['a','b','c'])
  end if
 type is(sparse_pca)
  if(mode/=0)z=reducer%fit_transform(x)
  if(mode==2)then
   names=reducer%get_feature_names_out(['a','b'])
  else
   names=reducer%get_feature_names_out(['a','b','c'])
  end if
 type is(mini_batch_sparse_pca)
  if(mode/=0)z=reducer%fit_transform(x)
  if(mode==2)then
   names=reducer%get_feature_names_out(['a','b'])
  else
   names=reducer%get_feature_names_out(['a','b','c'])
  end if
 type is(dictionary_learning)
  if(mode/=0)z=reducer%fit_transform(x)
  if(mode==2)then
   names=reducer%get_feature_names_out(['a','b'])
  else
   names=reducer%get_feature_names_out(['a','b','c'])
  end if
 type is(mini_batch_dictionary_learning)
  if(mode/=0)z=reducer%fit_transform(x)
  if(mode==2)then
   names=reducer%get_feature_names_out(['a','b'])
  else
   names=reducer%get_feature_names_out(['a','b','c'])
  end if
 type is(sparse_coder)
  if(mode/=0)z=reducer%fit_transform(x)
  if(mode==2)then
   names=reducer%get_feature_names_out(['a','b'])
  else
   names=reducer%get_feature_names_out(['a','b','c'])
  end if
 end select
 do i=1,size(names)
  print '(a)',names(i)
 end do
end program
