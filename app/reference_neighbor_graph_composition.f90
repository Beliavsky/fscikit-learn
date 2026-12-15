program reference_neighbor_graph_composition
 use sklearn_common,only:dp,require
 use sklearn_pipeline,only:pipeline
 use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
 use sklearn_neighbors,only:kneighbors_classifier,neighbor_metric_parameters
 use sklearn_feature_composition,only:composition_matrix,column_transformer,feature_union,clone_model
 use sklearn_feature_extraction,only:feature_string
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_validation,only:cross_val_predict,cross_validation_options
 use sklearn_model_selection,only:stratified_kfold,index_split
 use sklearn_libsvm_sparse,only:sparse_rows
 use sklearn_sparse_indexing,only:csr_columns
 use sklearn_pairwise_protocol,only:component_pairwise
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(kneighbors_transformer)::kn,empty_kn
 type(radius_neighbors_transformer)::rn,empty_rn
 type(kneighbors_classifier)::classifier,empty_classifier
 type(pipeline)::model,inner,empty_pipeline
 type(column_transformer)::columns,empty_columns
 type(feature_union)::joined,empty_union
 type(composition_matrix)::z
 type(csr_matrix)::sx,sq
 type(neighbor_metric_parameters)::params
 type(feature_string),allocatable::names(:)
 type(cross_validation_options)::options
 type(stratified_kfold)::splitter
 type(index_split),allocatable::folds(:)
 class(*),allocatable::fold_model
 type(csr_matrix)::fold_train,fold_test
 real(dp),allocatable::x(:,:),q(:,:),probability(:,:),truth(:),matrix(:,:)
 integer,allocatable::target(:),labels(:),itarget(:),selected(:)
 integer::family,kind,n,p,m,storage,query_storage,op,k,clf_k,leaf,status,i,j,params_features,names_count
 real(dp)::radius,power,threshold,score
 character(16)::metric,algorithm,mode,weights,kernel_metric
 logical::object_metric
 character(32)::variant
 do
  read(*,*,iostat=status)family,kind,n,p,m,storage,query_storage,op,k,radius,power,metric,algorithm, &
   leaf,variant,mode,clf_k,weights,threshold
  if(status/=0)exit
  allocate(x(n,p),q(m,p),target(n))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  do i=1,n
   select case(mod(i-1,3));case(0);target(i)=2;case(1);target(i)=5;case(2);target(i)=9;end select
  end do
  sx=csr_from_dense(x,store_zeros=metric=='precomputed');sq=csr_from_dense(q,store_zeros=metric=='precomputed')
  model=empty_pipeline;inner=empty_pipeline;columns=empty_columns;joined=empty_union
  kn=empty_kn;rn=empty_rn;classifier=empty_classifier
  params_features=p
  if(family==2.and.metric/='precomputed')params_features=2
  object_metric=index(variant,'object_')==1;kernel_metric=metric
  if(variant=='object_euclidean_override')then
   params=parameter_values('none',params_features);kernel_metric='euclidean'
  else if(object_metric)then
   params=parameter_values(trim(variant(8:)),params_features)
  else
   params=parameter_values(variant,params_features)
  end if
  kn%metric=metric;kn%algorithm=algorithm;kn%p=power;kn%leaf_size=leaf;kn%metric_params=params
  kn%mode=mode;kn%n_neighbors=k
  rn%metric=metric;rn%algorithm=algorithm;rn%p=power;rn%leaf_size=leaf;rn%metric_params=params
  rn%mode=mode;rn%radius=radius
  if(object_metric)then
   allocate(kn%metric_object,source=params%kernel(kernel_metric,power))
   allocate(rn%metric_object,source=params%kernel(kernel_metric,power))
  end if
  classifier%n_neighbors=clf_k;classifier%metric='precomputed';classifier%weights=weights
  if(family==2)then
   allocate(columns%transformers(1));columns%transformers(1)%name='graph';columns%sparse_threshold=threshold
   if(metric=='precomputed')then
    columns%transformers(1)%columns=[(j,j=1,p)]
   else
    columns%transformers(1)%columns=[1,3]
   end if
   if(kind==0)then
    allocate(columns%transformers(1)%model,source=kn)
   else
    allocate(columns%transformers(1)%model,source=rn)
   end if
   if(op==1)then
    if(storage==0)then
     z=columns%fit_transform_mixed(x)
    else
     z=columns%fit_transform_mixed(sx)
    end if
   else
    if(storage==0)then
     call columns%fit(x)
    else
     call columns%fit(sx)
    end if
    if(op==2)then
     if(storage==0)then
      z=columns%transform_mixed(x)
     else
      z=columns%transform_mixed(sx)
     end if
    else if(query_storage==0)then
     z=columns%transform_mixed(q)
    else
     z=columns%transform_mixed(sq)
    end if
   end if
   names=columns%get_feature_names_out()
  else if(family==3)then
   allocate(joined%transformer_list(2));joined%transformer_list(1)%name='graph'
   joined%transformer_list(2)%name='raw';joined%transformer_list(2)%action='passthrough'
   if(kind==0)then
    allocate(joined%transformer_list(1)%model,source=kn)
   else
    allocate(joined%transformer_list(1)%model,source=rn)
   end if
   if(op==1)then
    if(storage==0)then
     z=joined%fit_transform_mixed(x)
    else
     z=joined%fit_transform_mixed(sx)
    end if
   else
    if(storage==0)then
     call joined%fit(x)
    else
     call joined%fit(sx)
    end if
    if(op==2)then
     if(storage==0)then
      z=joined%transform_mixed(x)
     else
      z=joined%transform_mixed(sx)
     end if
    else if(query_storage==0)then
     z=joined%transform_mixed(q)
    else
     z=joined%transform_mixed(sq)
    end if
   end if
   names=joined%get_feature_names_out()
  else
   allocate(inner%steps(1));inner%steps(1)%name='graph'
   if(kind==0)then
    allocate(inner%steps(1)%model,source=kn)
   else
    allocate(inner%steps(1)%model,source=rn)
   end if
   if(family==0)then
    model=inner
   else
    allocate(model%steps(2));model%steps(1)%name='graph';model%steps(2)%name='classifier'
    if(family==4)then
     allocate(model%steps(1)%model,source=inner)
    else if(kind==0)then
     allocate(model%steps(1)%model,source=kn)
    else
     allocate(model%steps(1)%model,source=rn)
    end if
    allocate(model%steps(2)%model,source=classifier)
   end if
   if(family==5)then
    options%cv=3
    if(storage==0)then
     matrix=cross_val_predict(model,x,target,options)
    else
     ! CSR CV is an explicit clone/split/fit/predict composition check, not
     ! a claim that the public dense cross_val_predict has a CSR overload.
     splitter%n_splits=3;folds=splitter%split(target);allocate(matrix(n,1))
     do i=1,size(folds)
      call clone_model(model,fold_model)
      select type(fold_model)
      type is(pipeline)
       fold_train=sparse_rows(sx,folds(i)%train);fold_test=sparse_rows(sx,folds(i)%test)
       if(component_pairwise(fold_model))then
        fold_train=csr_columns(fold_train,folds(i)%train)
        fold_test=csr_columns(fold_test,folds(i)%train)
       end if
       call fold_model%fit(fold_train,target(folds(i)%train))
       matrix(folds(i)%test,1)=real(fold_model%predict_class_mutable(fold_test),dp)
      class default
       call require(.false.,'CV clone must retain Pipeline dynamic type')
      end select
     end do
    end if
    write(*,'(*(i0,1x))')shape(matrix)
    write(*,'(*(es26.17e3,1x))')transpose(matrix)
   else if(family==0)then
    if(op==1)then
     if(storage==0)then
      z=model%fit_transform_mixed(x)
     else
      z=model%fit_transform_mixed(sx)
     end if
    else
     if(storage==0)then
      call model%fit(x)
     else
      call model%fit(sx)
     end if
     if(op==2)then
      if(storage==0)then
       z=model%transform_mixed(x)
      else
       z=model%transform_mixed(sx)
      end if
     else if(query_storage==0)then
      z=model%transform_mixed(q)
     else
      z=model%transform_mixed(sq)
     end if
    end if
    names=model%get_feature_names_out()
   else
    if(storage==0)then
     call model%fit(x,target)
    else
     call model%fit(sx,target)
    end if
    if(op==2)then
     itarget=target
     if(storage==0)then
      labels=model%predict_class_mutable(x);probability=model%predict_proba_mutable(x);score=model%score_mutable(x,itarget)
     else
      labels=model%predict_class_mutable(sx);probability=model%predict_proba_mutable(sx);score=model%score_mutable(sx,itarget)
     end if
    else
     allocate(itarget(m))
     do i=1,m
      select case(mod(i-1,3));case(0);itarget(i)=2;case(1);itarget(i)=5;case(2);itarget(i)=9;end select
     end do
     if(query_storage==0)then
      labels=model%predict_class_mutable(q);probability=model%predict_proba_mutable(q);score=model%score_mutable(q,itarget)
     else
      labels=model%predict_class_mutable(sq);probability=model%predict_proba_mutable(sq);score=model%score_mutable(sq,itarget)
     end if
    end if
    write(*,'(*(i0,1x))')shape(probability)
    write(*,'(*(i0,1x))')labels
    write(*,'(*(i0,1x))')model%classes_
    write(*,'(*(es26.17e3,1x))')transpose(probability)
    write(*,'(es26.17e3)')score
   end if
  end if
  if(family==0.or.family==2.or.family==3)then
   if(z%is_sparse())then
    write(*,'(*(i0,1x))')1,z%n_rows(),z%n_cols(),z%sparse%nnz()
    write(*,'(*(i0,1x))')z%sparse%indptr
    write(*,'(*(i0,1x))')z%sparse%indices
    write(*,'(*(es26.17e3,1x))')z%sparse%data
   else
    write(*,'(*(i0,1x))')0,z%n_rows(),z%n_cols(),size(z%dense)
    write(*,'(a)')''
    write(*,'(a)')''
    write(*,'(*(es26.17e3,1x))')transpose(z%dense)
   end if
   write(*,'(i0)')size(names)
   do i=1,size(names);write(*,'(a)')names(i)%text;end do
  end if
  deallocate(x,q,target)
  if(allocated(labels))deallocate(labels)
  if(allocated(probability))deallocate(probability)
  if(allocated(itarget))deallocate(itarget)
  if(allocated(names))deallocate(names)
  if(allocated(matrix))deallocate(matrix)
  if(allocated(folds))deallocate(folds)
  if(allocated(fold_model))deallocate(fold_model)
 end do
contains
  function parameter_values(which,features)result(value)
    character(*),intent(in)::which
    integer,intent(in)::features
    type(neighbor_metric_parameters)::value
    real(dp)::variance(features),precision(features,features),weights(features)
    integer::j
    variance=[(1._dp+.25_dp*j,j=1,features)];weights=[(.25_dp+.5_dp*j,j=1,features)]
    precision=0
    do j=1,features;precision(j,j)=1/variance(j);end do
    if(features>1)then
      precision(1,2)=.05_dp;precision(2,1)=.05_dp
    end if
    select case(which)
    case('none')
    case('weights');value%w=weights
    case('weighted');value%p=3;value%w=weights
    case('weighted_half');value%p=.5_dp;value%w=weights
    case('p1');value%p=1
    case('p2');value%p=2
    case('p3');value%p=3
    case('p_half');value%p=.5_dp
    case('p_zero');value%p=0
    case('p_nan');value%p=ieee_value(0._dp,ieee_quiet_nan)
    case('variance');value%v=variance
    case('variance_wrong');value%v=[variance,1._dp]
    case('variance_zero');value%v=spread(0._dp,1,features)
    case('precision');value%vi=precision
    case('precision_wrong');allocate(value%vi(features+1,features+1));value%vi=1
    case('covariance');allocate(value%covariance(features,features));value%covariance=0
      do j=1,features;value%covariance(j,j)=variance(j);end do
    case('covariance_precision');value%vi=precision
      allocate(value%covariance(features,features));value%covariance=0
      do j=1,features;value%covariance(j,j)=variance(j);end do
    case default;call require(.false.,'unknown parameter fixture')
    end select
  end function
end program
