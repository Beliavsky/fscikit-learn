program reference_decomposition_composition_driver
 use sklearn_common,only:dp,require
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_fast_ica,only:fast_ica
 use sklearn_factor_analysis,only:factor_analysis
 use sklearn_kernel_pca,only:kernel_pca
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_linear_model,only:ridge
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(pipeline)::model,prefix
 type(column_transformer)::column
 type(feature_union)::combined
 type(standard_scaler)::scale
 type(ridge)::tail
 type(fast_ica)::ica
 type(factor_analysis)::fa
 type(kernel_pca)::kpca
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
   fa=factor_analysis();fa%n_components=k;fa%max_iter=limit
   if(mod(variant,2)==1)fa%svd_method='randomized'
   if(mod(variant/2,3)==1)fa%rotation='varimax'
   if(mod(variant/2,3)==2)fa%rotation='quartimax'
   allocate(reducer,source=fa)
  case(1)
   ica=fast_ica();ica%n_components=k;ica%max_iter=limit
   if(mod(variant,2)==1)ica%algorithm='deflation'
   if(mod(variant/2,3)==1)ica%whiten='arbitrary-variance'
   if(mod(variant/2,3)==2)ica%whiten='none'
   actual=k;if(k==0)actual=width
   actual=min(actual,width);if(ica%whiten=='none')actual=width
   allocate(ica%w_init(actual,actual));ica%w_init=0
   do j=1,actual
    do i=1,actual
     ica%w_init(i,j)=.03_dp*((i-1)*actual+j-1)
    end do
    ica%w_init(j,j)=ica%w_init(j,j)+1
   end do
   allocate(reducer,source=ica)
  case(2)
   kpca=kernel_pca();kpca%n_components=k;kpca%kernel='rbf';kpca%gamma=.4_dp
   if(mod(variant,3)==1)kpca%eigen_solver='randomized'
   if(mod(variant,3)==2)kpca%eigen_solver='arpack'
   kpca%fit_inverse_transform=scenario==0.and.storage==0
   allocate(reducer,source=kpca)
  end select
  tail=ridge();tail%alpha=.3_dp;can_inverse=.false.
  select case(scenario)
  case(0,1)
   model=pipeline();allocate(model%steps(2+scenario));scale=standard_scaler();scale%with_mean=storage==0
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
   names=prefix%get_feature_names_out();can_inverse=scenario==0.and.prefix%can_inverse().and.(kind/=2.or.storage==0)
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
  print *,fit%n_cols(),merge(1,0,fit%is_sparse()),merge(1,0,query%is_sparse()),merge(1,0,can_inverse)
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
