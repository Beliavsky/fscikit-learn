program reference_feature_agg_composition
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:feature_agglomeration
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_linear_model,only:ridge
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_feature_extraction,only:feature_string
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_sparse,only:csr_from_arrays
 use sklearn_parameter_space,only:param,parameter_value
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 implicit none
 type(feature_agglomeration)::agg,empty_agg
 type(pipeline)::pipe,inner,empty_pipe
 type(feature_union)::joined,empty_union
 type(column_transformer)::columns,empty_columns
 type(standard_scaler)::scale
 type(ridge)::reg
 class(*),allocatable::estimator
 class(grid_search_cv),allocatable::search
 type(feature_string),allocatable::names(:)
 type(parameter_value)::value
 real(dp),allocatable::x(:,:),q(:,:),y(:),train(:,:),query(:,:),back(:,:)
 integer::n,p,m,family,pool,conn,randomized,ios,i,nc
 character(16)::linkage
 character(:),allocatable::prefix
 do
  read(*,*,iostat=ios)n,p,m,family,pool,conn,randomized,linkage
  if(ios/=0)exit
  allocate(x(n,p),q(m,p),y(n))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  read(*,*)y
  agg=empty_agg;agg%linkage=linkage;agg%compute_distances=.true.;agg%pooling_func='callable'
  select case(pool)
  case(0);agg%pooling_function=>mean_pool
  case(1);agg%pooling_function=>max_pool
  case(2);agg%pooling_function=>range_pool
  end select
  if(conn==1)agg%connectivity_function=>connect
  pipe=empty_pipe;inner=empty_pipe;joined=empty_union;columns=empty_columns
  allocate(pipe%steps(2));pipe%steps(1)%name='scale';pipe%steps(2)%name='agg'
  allocate(pipe%steps(1)%model,source=scale);allocate(pipe%steps(2)%model,source=agg)
  allocate(names(0));allocate(back(0,0))
  select case(family)
  case(0)
   train=pipe%fit_transform(x);query=pipe%transform(q);back=pipe%inverse_transform(query);names=pipe%get_feature_names_out()
  case(1,6)
   pipe=empty_pipe;allocate(pipe%steps(2));pipe%steps(1)%name='agg';pipe%steps(2)%name='reg'
   allocate(pipe%steps(1)%model,source=agg);reg%alpha=.4_dp;allocate(pipe%steps(2)%model,source=reg)
   if(family==1)then
    call pipe%fit(x,y);train=reshape(pipe%predict(x),[n,1]);query=reshape(pipe%predict(q),[m,1])
   end if
  case(2)
   allocate(columns%transformers(1));columns%transformers(1)%name='agg';columns%transformers(1)%columns=[1,3,4]
   allocate(columns%transformers(1)%model,source=agg);columns%remainder%action='passthrough'
   train=columns%fit_transform(x);query=columns%transform(q);names=columns%get_feature_names_out()
  case(3)
   allocate(joined%transformer_list(2));joined%transformer_list(1)%name='agg';joined%transformer_list(1)%weight=.75_dp
   allocate(joined%transformer_list(1)%model,source=agg)
   joined%transformer_list(2)%name='identity';joined%transformer_list(2)%action='passthrough';joined%transformer_list(2)%weight=1.25_dp
   train=joined%fit_transform(x);query=joined%transform(q);names=joined%get_feature_names_out()
  case(4)
   inner=pipe;pipe=empty_pipe;allocate(pipe%steps(1));pipe%steps(1)%name='nested';allocate(pipe%steps(1)%model,source=inner)
   train=pipe%fit_transform(x);query=pipe%transform(q);back=pipe%inverse_transform(query);names=pipe%get_feature_names_out()
  end select
  if(family>=5)then
   if(randomized==0)then;allocate(grid_search_cv::search)
   else
    allocate(randomized_search_cv::search)
    select type(search);type is(randomized_search_cv);search%n_iter=4;search%random_state=42;end select
   end if
   prefix='';if(family==6)prefix='agg__'
   if(family==5)then;allocate(search%estimator,source=agg);search%scorer_func=>score
   else;allocate(search%estimator,source=pipe);search%scoring='neg_mean_squared_error';end if
   search%cv=3;search%return_train_score=.true.
   allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
   search%param_grid(1)%axes(1)%name=prefix//'n_clusters';search%param_grid(1)%axes(1)%values=[param(1),param(2),param(3)]
   search%param_grid(1)%axes(2)%name=prefix//'pooling_func';search%param_grid(1)%axes(2)%values=[param(agg%pooling_function),param(range_pool)]
   if(family==5)then
    call search%fit(x);train=search%transform(x);query=search%transform(q);back=search%inverse_transform(query)
   else
    call search%fit(x,y);train=reshape(search%predict(x),[n,1]);query=reshape(search%predict(q),[m,1])
   end if
  end if
  write(*,'(*(es26.17e3,1x))')transpose(train)
  write(*,'(*(es26.17e3,1x))')transpose(query)
  write(*,'(*(es26.17e3,1x))')transpose(back)
  do i=1,size(names);write(*,'(a,1x)',advance='no')names(i)%text;end do
  write(*,*)
  if(family>=5)then
   write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(:,1)
   write(*,'(*(i0,1x))')search%cv_results_%rank_test_score(:,1)
   nc=size(search%cv_results_%params)
   do i=1,nc
    value=search%cv_results_%params(i)%get(prefix//'n_clusters');write(*,'(i0,1x)',advance='no')value%as_integer()
    value=search%cv_results_%params(i)%get(prefix//'pooling_func');write(*,'(i0,1x)',advance='no')merge(1,0,associated(value%pooling_function,range_pool))
   end do
   write(*,*);write(*,'(i0,1x,es26.17e3,1x,i0)')search%best_index_-1,search%best_score_,size(train,2)
   deallocate(search)
  else
   write(*,*);write(*,*);write(*,*);write(*,'(i0)')size(train,2)
  end if
  deallocate(x,q,y,names,back)
 end do
contains
 function mean_pool(a)result(v)
  real(dp),intent(in)::a(:,:)
  real(dp),allocatable::v(:)
  v=sum(a,dim=2)/size(a,2)
 end function
 function max_pool(a)result(v)
  real(dp),intent(in)::a(:,:)
  real(dp),allocatable::v(:)
  v=maxval(a,dim=2)
 end function
 function range_pool(a)result(v)
  real(dp),intent(in)::a(:,:)
  real(dp),allocatable::v(:)
  v=maxval(a,dim=2)-minval(a,dim=2)
 end function
 function connect(a)result(graph)
  real(dp),intent(in)::a(:,:)
  type(composition_matrix)::graph
  integer::j,n
  n=size(a,1);graph%sparse=csr_from_arrays(n,n,[(j,j=1,n),n],[(j,j=2,n)],[(1._dp,j=2,n)])
 end function
 function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp)::v
  v=-100
  select type(model);type is(feature_agglomeration);v=-real(model%n_clusters_,dp);end select
 end function
end program
