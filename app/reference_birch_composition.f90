program reference_birch_composition
 use sklearn_common,only:dp
 use sklearn_cluster,only:birch
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_linear_model,only:ridge
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_extraction,only:feature_string
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_parameter_space,only:param,parameter_value
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 implicit none
 type(birch)::agg,empty_agg
 type(pipeline)::pipe,inner,empty_pipe
 type(feature_union)::joined,empty_union
 type(column_transformer)::columns,empty_columns
 type(standard_scaler)::scale
 type(ridge)::reg
 type(csr_matrix)::sx,sq
 type(composition_matrix)::trainbox,querybox
 class(grid_search_cv),allocatable::search
 type(feature_string),allocatable::names(:)
 type(parameter_value)::value
 real(dp),allocatable::x(:,:),q(:,:),y(:),train(:,:),query(:,:),prediction(:)
 integer,allocatable::labels(:)
 integer::n,p,m,family,issparse,compute,randomized,clusters,branching,ios,i,nc,k
 real(dp)::threshold
 character(:),allocatable::prefix
 do
  read(*,*,iostat=ios)n,p,m,family,issparse,compute,randomized,clusters,threshold,branching
  if(ios/=0)exit
  allocate(x(n,p),q(m,p),y(n))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  read(*,*)y
  sx=csr_from_dense(x);sq=csr_from_dense(q)
  agg=empty_agg;agg%n_clusters=clusters;agg%threshold=threshold;agg%branching_factor=branching;agg%compute_labels=compute==1
  pipe=empty_pipe;inner=empty_pipe;joined=empty_union;columns=empty_columns
  scale%with_mean=.false.
  allocate(pipe%steps(2));pipe%steps(1)%name='scale';pipe%steps(2)%name='birch'
  allocate(pipe%steps(1)%model,source=scale);allocate(pipe%steps(2)%model,source=agg)
  allocate(names(0),prediction(0))
  select case(family)
  case(0,4)
   if(family==4)then
    inner=pipe;pipe=empty_pipe;allocate(pipe%steps(1));pipe%steps(1)%name='nested';allocate(pipe%steps(1)%model,source=inner)
   end if
   if(issparse==0)then
    trainbox=pipe%fit_transform_mixed(x);querybox=pipe%transform_mixed(q)
    if(compute==1)then;labels=pipe%fit_predict(x);prediction=real(labels,dp);end if
    prediction=[prediction,pipe%predict(x),pipe%predict(q)]
   else
    trainbox=pipe%fit_transform_mixed(sx);querybox=pipe%transform_mixed(sq)
    if(compute==1)then;labels=pipe%fit_predict(sx);prediction=real(labels,dp);end if
    prediction=[prediction,pipe%predict(sx),pipe%predict(sq)]
   end if
   train=trainbox%to_dense();query=querybox%to_dense();names=pipe%get_feature_names_out()
  case(1,6)
   pipe=empty_pipe;allocate(pipe%steps(2));pipe%steps(1)%name='birch';pipe%steps(2)%name='reg'
   allocate(pipe%steps(1)%model,source=agg);reg%alpha=.4_dp;allocate(pipe%steps(2)%model,source=reg)
   if(family==1)then
    if(issparse==0)then
     call pipe%fit(x,y);train=reshape(pipe%predict(x),[n,1]);query=reshape(pipe%predict(q),[m,1])
    else
     call pipe%fit(sx,y);train=reshape(pipe%predict(sx),[n,1]);query=reshape(pipe%predict(sq),[m,1])
    end if
   end if
  case(2)
   allocate(columns%transformers(1));columns%transformers(1)%name='birch';columns%transformers(1)%columns=[1,3,4]
   allocate(columns%transformers(1)%model,source=agg);columns%remainder%action='passthrough';columns%sparse_threshold=0
   if(issparse==0)then
    trainbox=columns%fit_transform_mixed(x);querybox=columns%transform_mixed(q)
   else
    trainbox=columns%fit_transform_mixed(sx);querybox=columns%transform_mixed(sq)
   end if
   train=trainbox%to_dense();query=querybox%to_dense();names=columns%get_feature_names_out()
  case(3)
   allocate(joined%transformer_list(2));joined%transformer_list(1)%name='birch';joined%transformer_list(1)%weight=.75_dp
   allocate(joined%transformer_list(1)%model,source=agg)
   joined%transformer_list(2)%name='identity';joined%transformer_list(2)%action='passthrough';joined%transformer_list(2)%weight=1.25_dp
   if(issparse==0)then
    trainbox=joined%fit_transform_mixed(x);querybox=joined%transform_mixed(q)
   else
    trainbox=joined%fit_transform_mixed(sx);querybox=joined%transform_mixed(sq)
   end if
   train=trainbox%to_dense();query=querybox%to_dense();names=joined%get_feature_names_out()
  end select
  if(family>=5)then
   if(randomized==0)then;allocate(grid_search_cv::search)
   else
    allocate(randomized_search_cv::search)
    select type(search);type is(randomized_search_cv);search%n_iter=3;search%random_state=42;end select
   end if
   prefix='';if(family==6)prefix='birch__'
   if(family==5)then;allocate(search%estimator,source=agg);search%scorer_func=>score
   else;allocate(search%estimator,source=pipe);search%scoring='neg_mean_squared_error';end if
   search%cv=3;allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
   search%param_grid(1)%axes(1)%name=prefix//'n_clusters';search%param_grid(1)%axes(1)%values=[param(),param(2)]
   search%param_grid(1)%axes(2)%name=prefix//'threshold';search%param_grid(1)%axes(2)%values=[param(.2_dp),param(.7_dp)]
   if(family==5)then
    call search%fit(x);train=search%transform(x);query=search%transform(q)
    prediction=real([search%predict_class(x),search%predict_class(q)],dp)
   else
    call search%fit(x,y);train=reshape(search%predict(x),[n,1]);query=reshape(search%predict(q),[m,1])
   end if
  end if
  write(*,'(*(es26.17e3,1x))')transpose(train)
  write(*,'(*(es26.17e3,1x))')transpose(query)
  write(*,'(*(es26.17e3,1x))')prediction
  do i=1,size(names);write(*,'(a,1x)',advance='no')names(i)%text;end do
  write(*,*)
  if(family>=5)then
   write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(:,1)
   write(*,'(*(i0,1x))')search%cv_results_%rank_test_score(:,1)
   nc=size(search%cv_results_%params)
   do i=1,nc
    value=search%cv_results_%params(i)%get(prefix//'n_clusters');k=0;if(value%kind/=5)k=value%as_integer()
    write(*,'(i0,1x)',advance='no')k
    value=search%cv_results_%params(i)%get(prefix//'threshold');write(*,'(es26.17e3,1x)',advance='no')value%as_real()
   end do
   write(*,*);write(*,'(i0,1x,es26.17e3,1x,i0)')search%best_index_-1,search%best_score_,size(train,2)
   deallocate(search)
  else
   write(*,*);write(*,*);write(*,*)
   k=0;if(family/=1)k=merge(1,0,trainbox%is_sparse())
   write(*,'(2(i0,1x))')size(train,2),k
  end if
  deallocate(x,q,y,names,prediction)
 end do
contains
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=-100
  select type(model);type is(birch);v=-real(size(model%subcluster_centers_,1),dp);end select
 end function
end program
