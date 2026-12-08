program reference_decomposition_search_driver
 use sklearn_common,only:dp,require
 use sklearn_decomposition
 use sklearn_pipeline,only:pipeline
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_search,only:grid_search_cv,param
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_linear_model,only:ridge
 implicit none
 class(*),allocatable::prototype,reducer
 type(pipeline)::chain,outer
 type(transformed_target_regressor)::target
 type(feature_union)::combined
 type(column_transformer)::columns
 type(standard_scaler)::scale
 type(ridge)::tail
 type(grid_search_cv)::search
 real(dp),allocatable::x(:,:),q(:,:),y(:,:),weights(:),used_weights(:),prediction(:,:),before(:,:),after(:,:),v(:)
 character(:),allocatable::prefix,option,countkey
 integer::n,p,kind,layout,rank,weighted,prefit,ios,number,i,j,width
 number=0
 do
  read(*,*,iostat=ios)n,p,kind,layout,rank,weighted,prefit
  if(ios<0)exit
  call require(ios==0,'invalid decomposition search request')
  allocate(x(n,p),q(3,p),y(n,2),weights(n));read(*,*)x;read(*,*)q;read(*,*)y;read(*,*)weights
  width=3;if(layout==2)width=2
  select case(kind)
  case(0)
   block
    type(incremental_pca)::r
    r%n_components=2;r%batch_size=7
    allocate(reducer,source=r)
   end block
  case(1)
   block
    type(fast_ica)::r
    r%n_components=2;r%max_iter=1
    allocate(reducer,source=r)
   end block
  case(2)
   block
    type(factor_analysis)::r
    r%n_components=2;r%max_iter=1
    allocate(reducer,source=r)
   end block
  case(3)
   block
    type(kernel_pca)::r
    r%n_components=2;r%kernel='rbf';r%gamma=.4_dp;r%fit_inverse_transform=.true.
    allocate(reducer,source=r)
   end block
  case(4)
   block
    type(nmf)::r
    r%n_components=2;r%max_iter=1;r%init='random';r%tol=0
    allocate(reducer,source=r)
   end block
  case(5)
   block
    type(mini_batch_nmf)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%init='random';r%transform_max_iter=5;r%tol=0;r%max_no_improvement=-1
    allocate(reducer,source=r)
   end block
  case(6)
   block
    type(latent_dirichlet_allocation)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%max_doc_update_iter=15
    allocate(reducer,source=r)
   end block
  case(7)
   block
    type(sparse_pca)::r
    r%n_components=2;r%max_iter=1;r%alpha=.2_dp
    allocate(reducer,source=r)
   end block
  case(8)
   block
    type(mini_batch_sparse_pca)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%alpha=.2_dp;r%tol=0;r%max_no_improvement=-1
    allocate(reducer,source=r)
   end block
  case(9)
   block
    type(dictionary_learning)::r
    r%n_components=2;r%max_iter=1;r%alpha=.2_dp;r%transform_algorithm='threshold';r%transform_alpha=.1_dp
    allocate(reducer,source=r)
   end block
  case(10)
   block
    type(mini_batch_dictionary_learning)::r
    r%n_components=2;r%max_iter=1;r%batch_size=7;r%alpha=.2_dp;r%transform_algorithm='threshold';r%transform_alpha=.1_dp;r%tol=0;r%max_no_improvement=-1
    allocate(reducer,source=r)
   end block
  case(11)
   block
    type(sparse_coder)::r
    allocate(r%dictionary(2,width));do j=1,width;do i=1,2;r%dictionary(i,j)=sin(real(i*3+j,dp))+.1_dp*i;end do;end do;r%transform_algorithm='threshold';r%transform_alpha=.1_dp;r%transform_n_nonzero_coefs=1
    allocate(reducer,source=r)
   end block
  end select
  if(layout==5)then
   select type(reducer)
   type is(kernel_pca);reducer%kernel='precomputed';reducer%fit_inverse_transform=.false.
   end select
  end if
  chain=pipeline();scale=standard_scaler();scale%with_mean=.false.;tail=ridge();tail%alpha=.3_dp
  if(layout==5)then
   allocate(chain%steps(2));chain%steps(1)%name='reduce';allocate(chain%steps(1)%model,source=reducer)
   chain%steps(2)%name='tail';allocate(chain%steps(2)%model,source=tail);prefix='reduce__'
  else
   allocate(chain%steps(3));chain%steps(1)%name='scale';allocate(chain%steps(1)%model,source=scale)
   chain%steps(3)%name='tail';allocate(chain%steps(3)%model,source=tail)
   select case(layout)
   case(1)
    combined=feature_union();allocate(combined%transformer_list(2));combined%transformer_list(1)%name='reduce'
    allocate(combined%transformer_list(1)%model,source=reducer);combined%transformer_list(1)%weight=1.3_dp
    combined%transformer_list(2)%name='raw';combined%transformer_list(2)%action='passthrough'
    combined%transformer_list(2)%weight=-.25_dp;chain%steps(2)%name='features'
    allocate(chain%steps(2)%model,source=combined);prefix='features__reduce__'
   case(2)
    columns=column_transformer();allocate(columns%transformers(1));columns%transformers(1)%name='reduce'
    columns%transformers(1)%columns=[3,1];allocate(columns%transformers(1)%model,source=reducer)
    columns%remainder%action='passthrough';chain%steps(2)%name='features'
    allocate(chain%steps(2)%model,source=columns);prefix='features__reduce__'
   case default
    chain%steps(2)%name='reduce';allocate(chain%steps(2)%model,source=reducer);prefix='reduce__'
   end select
  end if
  select case(layout)
  case(3)
   outer=pipeline();allocate(outer%steps(1));outer%steps(1)%name='nested';allocate(outer%steps(1)%model,source=chain)
   allocate(prototype,source=outer);prefix='nested__'//prefix
  case(4)
   target=transformed_target_regressor();allocate(target%regressor,source=chain)
   scale=standard_scaler();allocate(target%transformer,source=scale)
   allocate(prototype,source=target);prefix='regressor__'//prefix
  case default
   allocate(prototype,source=chain)
  end select
  if(weighted==1)used_weights=weights
  if(prefit==1)then
   select type(prototype)
   type is(pipeline)
    if(rank==1)then
     call prototype%fit(x,y(:,1),used_weights)
    else
     call prototype%fit(x,y,used_weights)
    end if
    before=prototype%predict_matrix(q)
   type is(transformed_target_regressor)
    if(rank==1)then
     call prototype%fit(x,y(:,1),used_weights)
    else
     call prototype%fit(x,y,used_weights)
    end if
    before=prototype%predict_matrix(q)
   end select
  end if
  search=grid_search_cv();allocate(search%estimator,source=prototype);allocate(search%param_grid(1))
  allocate(search%param_grid(1)%axes(2));search%cv=3;search%scoring='neg_mean_squared_error';search%return_train_score=.true.
  countkey='n_components';if(kind==11)countkey='transform_alpha'
  search%param_grid(1)%axes(1)%name=prefix//countkey
  if(kind==11)then
   search%param_grid(1)%axes(1)%values=[param(.1_dp),param(.7_dp)]
  else
   search%param_grid(1)%axes(1)%values=[param(1),param(2)]
  end if
  select case(kind)
  case(0);option='whiten';search%param_grid(1)%axes(2)%values=[param(.false.),param(.true.)]
  case(1);option='whiten';search%param_grid(1)%axes(2)%values=[param('unit-variance'),param('arbitrary-variance')]
  case(2);option='noise_variance_init';search%param_grid(1)%axes(2)%values=[param(spread(.5_dp,1,width)),param(spread(1.5_dp,1,width))]
  case(3);option='gamma';search%param_grid(1)%axes(2)%values=[param(.2_dp),param(.6_dp)]
  case(4);option='solver';search%param_grid(1)%axes(2)%values=[param('mu'),param('cd')]
  case(5);option='beta_loss';search%param_grid(1)%axes(2)%values=[param(2._dp),param(1._dp)]
  case(6);option='learning_method';search%param_grid(1)%axes(2)%values=[param('batch'),param('online')]
  case(7:10);option='alpha';search%param_grid(1)%axes(2)%values=[param(.1_dp),param(.7_dp)]
  case(11);option='transform_algorithm';search%param_grid(1)%axes(2)%values=[param('threshold'),param('lasso_cd')]
  end select
  search%param_grid(1)%axes(2)%name=prefix//option
  if(layout==5)then
   search%param_grid(1)%axes(2)%name='tail__alpha';search%param_grid(1)%axes(2)%values=[param(.03_dp),param(.3_dp)]
  end if
  if(rank==1)then
   call search%fit(x,y(:,1),used_weights);v=search%predict(q);prediction=reshape(v,[3,1])
  else
   call search%fit(x,y,used_weights);prediction=search%predict_matrix(q)
  end if
  number=number+1;print '(a,i0)','CASE ',number
  print *,search%best_index_,search%best_score_
  print *,search%cv_results_%split_test_score;print *,search%cv_results_%split_train_score
  print *,search%cv_results_%mean_test_score;print *,search%cv_results_%std_test_score
  print *,search%cv_results_%rank_test_score;print *,prediction
  if(prefit==1)then
   select type(original=>search%estimator)
   type is(pipeline);after=original%predict_matrix(q)
   type is(transformed_target_regressor);after=original%predict_matrix(q)
   end select
   call require(all(before==after),'GridSearch changed prototype predictions');deallocate(before,after)
  end if
  print *,'prototype unchanged'
  if(allocated(used_weights))deallocate(used_weights)
  deallocate(x,q,y,weights,prototype,reducer)
 end do
end program
