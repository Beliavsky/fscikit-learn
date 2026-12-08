program reference_decomposition_parameters_driver
 use sklearn_common,only:dp,require
 use sklearn_decomposition
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 use sklearn_parameter_space,only:parameter_set
 implicit none
 class(*),allocatable::prototype,model
 type(parameter_set)::settings
 real(dp),allocatable::x(:,:),q(:,:),fit(:,:),train(:,:),query(:,:),inverse(:,:),before(:,:),after(:,:)
 character(:),allocatable::names(:)
 character(256)::buffer
 integer::kind,n,p,nparams,ios,number,a,i,j,count
 logical::invertible
 number=0
 do
  read(*,*,iostat=ios)n,p,kind,nparams
  if(ios<0)exit
  call require(ios==0,'invalid decomposition parameter request')
  allocate(x(n,p),q(3,p));read(*,*)x;read(*,*)q
  select case(kind)
  case(0)
   block
    type(incremental_pca)::r
    r%n_components=2;r%batch_size=7
    allocate(prototype,source=r)
   end block
  case(1)
   block
    type(fast_ica)::r
    r%n_components=2;r%max_iter=1
    allocate(prototype,source=r)
   end block
  case(2)
   block
    type(factor_analysis)::r
    r%n_components=2;r%max_iter=1
    allocate(prototype,source=r)
   end block
  case(3)
   block
    type(kernel_pca)::r
    r%n_components=2;r%kernel='rbf';r%gamma=.4_dp;r%fit_inverse_transform=.true.
    allocate(prototype,source=r)
   end block
  case(4)
   block
    type(nmf)::r
    r%n_components=2;r%max_iter=1;r%init='random';r%tol=0
    allocate(prototype,source=r)
   end block
  case(5)
   block
    type(mini_batch_nmf)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%init='random';r%transform_max_iter=5;r%tol=0;r%max_no_improvement=-1
    allocate(prototype,source=r)
   end block
  case(6)
   block
    type(latent_dirichlet_allocation)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%max_doc_update_iter=15
    allocate(prototype,source=r)
   end block
  case(7)
   block
    type(sparse_pca)::r
    r%n_components=2;r%max_iter=1;r%alpha=.2_dp
    allocate(prototype,source=r)
   end block
  case(8)
   block
    type(mini_batch_sparse_pca)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%alpha=.2_dp;r%tol=0;r%max_no_improvement=-1
    allocate(prototype,source=r)
   end block
  case(9)
   block
    type(dictionary_learning)::r
    r%n_components=2;r%max_iter=1;r%alpha=.2_dp;r%transform_algorithm='threshold';r%transform_alpha=.1_dp
    allocate(prototype,source=r)
   end block
  case(10)
   block
    type(mini_batch_dictionary_learning)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%alpha=.2_dp;r%transform_algorithm='threshold';r%transform_alpha=.1_dp;r%tol=0;r%max_no_improvement=-1
    allocate(prototype,source=r)
   end block
  case(11)
   block
    type(sparse_coder)::r
    allocate(r%dictionary(2,p));do j=1,p;do i=1,2;r%dictionary(i,j)=sin(real(i*3+j,dp))+.1_dp*i;end do;end do;r%transform_algorithm='threshold';r%transform_alpha=.1_dp;r%transform_n_nonzero_coefs=1
    allocate(prototype,source=r)
   end block
  end select
  select type(prototype)
  type is(incremental_pca);fit=prototype%fit_transform(x);before=prototype%transform(q)
  type is(fast_ica);fit=prototype%fit_transform(x);before=prototype%transform(q)
  type is(factor_analysis);fit=prototype%fit_transform(x);before=prototype%transform(q)
  type is(kernel_pca);fit=prototype%fit_transform(x);before=prototype%transform(q)
  type is(nmf);fit=prototype%fit_transform(x);before=prototype%transform(q)
  type is(mini_batch_nmf);fit=prototype%fit_transform(x);before=prototype%transform(q)
  type is(latent_dirichlet_allocation);fit=prototype%fit_transform(x);before=prototype%transform(q)
  type is(sparse_pca);fit=prototype%fit_transform(x);before=prototype%transform(q)
  type is(mini_batch_sparse_pca);fit=prototype%fit_transform(x);before=prototype%transform(q)
  type is(dictionary_learning);fit=prototype%fit_transform(x);before=prototype%transform(q)
  type is(mini_batch_dictionary_learning);fit=prototype%fit_transform(x);before=prototype%transform(q)
  type is(sparse_coder);fit=prototype%fit_transform(x);before=prototype%transform(q)
  end select
  allocate(model,source=prototype);call reset_search_clone(model)
  allocate(settings%items(nparams))
  do a=1,nparams
   read(*,*)buffer,settings%items(a)%value%kind;settings%items(a)%name=trim(buffer)
   associate(value=>settings%items(a)%value)
    select case(value%kind)
    case(1);read(*,*)value%real
    case(2);read(*,*)value%integer
    case(3);read(*,*)value%logical
    case(4);read(*,'(a)')buffer;value%text=trim(buffer)
    case(5)
    case(6);read(*,*)count;allocate(value%vector(count));read(*,*)value%vector
    end select
   end associate
  end do
  call set_search_params(model,settings);number=number+1;print '(a,i0)','CASE ',number
  select type(model)
  type is(incremental_pca)
   print *,3
   print '(a)','n_components'
   print *,model%n_components
   print '(a)','batch_size'
   print *,model%batch_size
   print '(a)','whiten'
   print *,model%whiten
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=.true.
   if(invertible)inverse=model%inverse_transform(query)
  type is(fast_ica)
   print *,8
   print '(a)','n_components'
   print *,model%n_components
   print '(a)','max_iter'
   print *,model%max_iter
   print '(a)','random_state'
   print *,model%random_state
   print '(a)','algorithm'
   print '(a)',trim(model%algorithm)
   print '(a)','whiten'
   print '(a)',trim(model%whiten)
   print '(a)','fun'
   print '(a)',trim(model%fun)
   print '(a)','whiten_solver'
   print '(a)',trim(model%whiten_solver)
   print '(a)','tol'
   print *,model%tol
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=.true.
   if(invertible)inverse=model%inverse_transform(query)
  type is(factor_analysis)
   print *,8
   print '(a)','n_components'
   print *,model%n_components
   print '(a)','max_iter'
   print *,model%max_iter
   print '(a)','tol'
   print *,model%tol
   print '(a)','rotation'
   print '(a)',trim(model%rotation)
   print '(a)','svd_method'
   print '(a)',trim(model%svd_method)
   print '(a)','iterated_power'
   print *,model%iterated_power
   print '(a)','random_state'
   print *,model%random_state
   print '(a)','noise_variance_init'
   if(allocated(model%noise_variance_init))then
    print *,model%noise_variance_init
   else
    print '(a)','NONE'
   end if
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=.false.
  type is(kernel_pca)
   print *,13
   print '(a)','n_components'
   print *,model%n_components
   print '(a)','degree'
   print *,model%degree
   print '(a)','iterated_power'
   print *,model%iterated_power
   print '(a)','random_state'
   print *,model%random_state
   print '(a)','max_iter'
   print *,model%max_iter
   print '(a)','tol'
   print *,model%tol
   print '(a)','gamma'
   print *,model%gamma
   print '(a)','coef0'
   print *,model%coef0
   print '(a)','alpha'
   print *,model%alpha
   print '(a)','remove_zero_eig'
   print *,model%remove_zero_eig
   print '(a)','fit_inverse_transform'
   print *,model%fit_inverse_transform
   print '(a)','eigen_solver'
   print '(a)',trim(model%eigen_solver)
   print '(a)','kernel'
   print '(a)',trim(model%kernel)
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=model%fit_inverse_transform
   if(invertible)inverse=model%inverse_transform(query)
  type is(nmf)
   print *,11
   print '(a)','n_components'
   print *,model%n_components
   print '(a)','max_iter'
   print *,model%max_iter
   print '(a)','random_state'
   print *,model%random_state
   print '(a)','tol'
   print *,model%tol
   print '(a)','alpha_W'
   print *,model%alpha_w
   print '(a)','alpha_H'
   print *,model%alpha_h
   print '(a)','l1_ratio'
   print *,model%l1_ratio
   print '(a)','beta_loss'
   print *,model%beta_loss
   print '(a)','shuffle'
   print *,model%shuffle
   print '(a)','solver'
   print '(a)',trim(model%solver)
   print '(a)','init'
   print '(a)',trim(model%init)
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=.true.
   if(invertible)inverse=model%inverse_transform(query)
  type is(mini_batch_nmf)
   print *,15
   print '(a)','n_components'
   print *,model%n_components
   print '(a)','batch_size'
   print *,model%batch_size
   print '(a)','max_iter'
   print *,model%max_iter
   print '(a)','random_state'
   print *,model%random_state
   print '(a)','max_no_improvement'
   print *,model%max_no_improvement
   print '(a)','fresh_restarts_max_iter'
   print *,model%fresh_restarts_max_iter
   print '(a)','transform_max_iter'
   print *,model%transform_max_iter
   print '(a)','beta_loss'
   print *,model%beta_loss
   print '(a)','tol'
   print *,model%tol
   print '(a)','alpha_W'
   print *,model%alpha_w
   print '(a)','alpha_H'
   print *,model%alpha_h
   print '(a)','l1_ratio'
   print *,model%l1_ratio
   print '(a)','forget_factor'
   print *,model%forget_factor
   print '(a)','fresh_restarts'
   print *,model%fresh_restarts
   print '(a)','init'
   print '(a)',trim(model%init)
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=.true.
   if(invertible)inverse=model%inverse_transform(query)
  type is(latent_dirichlet_allocation)
   print *,14
   print '(a)','n_components'
   print *,model%n_components
   print '(a)','max_iter'
   print *,model%max_iter
   print '(a)','batch_size'
   print *,model%batch_size
   print '(a)','evaluate_every'
   print *,model%evaluate_every
   print '(a)','max_doc_update_iter'
   print *,model%max_doc_update_iter
   print '(a)','random_state'
   print *,model%random_state
   print '(a)','doc_topic_prior'
   print *,model%doc_topic_prior
   print '(a)','topic_word_prior'
   print *,model%topic_word_prior
   print '(a)','learning_decay'
   print *,model%learning_decay
   print '(a)','learning_offset'
   print *,model%learning_offset
   print '(a)','total_samples'
   print *,model%total_samples
   print '(a)','perp_tol'
   print *,model%perp_tol
   print '(a)','mean_change_tol'
   print *,model%mean_change_tol
   print '(a)','learning_method'
   print '(a)',trim(model%learning_method)
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=.false.
  type is(sparse_pca)
   print *,7
   print '(a)','n_components'
   print *,model%n_components
   print '(a)','max_iter'
   print *,model%max_iter
   print '(a)','random_state'
   print *,model%random_state
   print '(a)','alpha'
   print *,model%alpha
   print '(a)','ridge_alpha'
   print *,model%ridge_alpha
   print '(a)','tol'
   print *,model%tol
   print '(a)','method'
   print '(a)',trim(model%method)
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=.true.
   if(invertible)inverse=model%inverse_transform(query)
  type is(mini_batch_sparse_pca)
   print *,10
   print '(a)','n_components'
   print *,model%n_components
   print '(a)','batch_size'
   print *,model%batch_size
   print '(a)','max_iter'
   print *,model%max_iter
   print '(a)','max_no_improvement'
   print *,model%max_no_improvement
   print '(a)','random_state'
   print *,model%random_state
   print '(a)','alpha'
   print *,model%alpha
   print '(a)','ridge_alpha'
   print *,model%ridge_alpha
   print '(a)','tol'
   print *,model%tol
   print '(a)','method'
   print '(a)',trim(model%method)
   print '(a)','shuffle'
   print *,model%shuffle
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=.true.
   if(invertible)inverse=model%inverse_transform(query)
  type is(dictionary_learning)
   print *,13
   print '(a)','n_components'
   print *,model%n_components
   print '(a)','max_iter'
   print *,model%max_iter
   print '(a)','random_state'
   print *,model%random_state
   print '(a)','alpha'
   print *,model%alpha
   print '(a)','tol'
   print *,model%tol
   print '(a)','fit_algorithm'
   print '(a)',trim(model%fit_algorithm)
   print '(a)','positive_dict'
   print *,model%positive_dict
   print '(a)','transform_algorithm'
   print '(a)',trim(model%transform_algorithm)
   print '(a)','transform_n_nonzero_coefs'
   print *,model%transform_n_nonzero_coefs
   print '(a)','transform_max_iter'
   print *,model%transform_max_iter
   print '(a)','transform_alpha'
   print *,model%transform_alpha
   print '(a)','split_sign'
   print *,model%split_sign
   print '(a)','positive_code'
   print *,model%positive_code
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=.false.
  type is(mini_batch_dictionary_learning)
   print *,16
   print '(a)','n_components'
   print *,model%n_components
   print '(a)','batch_size'
   print *,model%batch_size
   print '(a)','random_state'
   print *,model%random_state
   print '(a)','max_iter'
   print *,model%max_iter
   print '(a)','max_no_improvement'
   print *,model%max_no_improvement
   print '(a)','alpha'
   print *,model%alpha
   print '(a)','tol'
   print *,model%tol
   print '(a)','fit_algorithm'
   print '(a)',trim(model%fit_algorithm)
   print '(a)','positive_dict'
   print *,model%positive_dict
   print '(a)','shuffle'
   print *,model%shuffle
   print '(a)','transform_algorithm'
   print '(a)',trim(model%transform_algorithm)
   print '(a)','transform_n_nonzero_coefs'
   print *,model%transform_n_nonzero_coefs
   print '(a)','transform_max_iter'
   print *,model%transform_max_iter
   print '(a)','transform_alpha'
   print *,model%transform_alpha
   print '(a)','split_sign'
   print *,model%split_sign
   print '(a)','positive_code'
   print *,model%positive_code
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=.false.
  type is(sparse_coder)
   print *,6
   print '(a)','transform_algorithm'
   print '(a)',trim(model%transform_algorithm)
   print '(a)','transform_n_nonzero_coefs'
   print *,model%transform_n_nonzero_coefs
   print '(a)','transform_max_iter'
   print *,model%transform_max_iter
   print '(a)','transform_alpha'
   print *,model%transform_alpha
   print '(a)','split_sign'
   print *,model%split_sign
   print '(a)','positive_code'
   print *,model%positive_code
   fit=model%fit_transform(x);train=model%transform(x);query=model%transform(q);names=model%get_feature_names_out()
   invertible=.false.
  end select
  print *,size(fit,2),size(query,2),size(names),merge(1,0,invertible)
  print *,fit;print *,train;print *,query
  do i=1,size(names)
   print '(a)',names(i)
  end do
  if(allocated(inverse))then
   print *,inverse;deallocate(inverse)
  else
   print *
  end if
  select type(prototype)
  type is(incremental_pca);after=prototype%transform(q)
  type is(fast_ica);after=prototype%transform(q)
  type is(factor_analysis);after=prototype%transform(q)
  type is(kernel_pca);after=prototype%transform(q)
  type is(nmf);after=prototype%transform(q)
  type is(mini_batch_nmf);after=prototype%transform(q)
  type is(latent_dirichlet_allocation);after=prototype%transform(q)
  type is(sparse_pca);after=prototype%transform(q)
  type is(mini_batch_sparse_pca);after=prototype%transform(q)
  type is(dictionary_learning);after=prototype%transform(q)
  type is(mini_batch_dictionary_learning);after=prototype%transform(q)
  type is(sparse_coder);after=prototype%transform(q)
  end select
  call require(all(before==after),'search clone changed prototype outputs')
  print *,before;print *,after
  deallocate(x,q,prototype,model,settings%items)
 end do
end program
