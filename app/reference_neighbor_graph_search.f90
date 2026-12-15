program reference_neighbor_graph_search
 use sklearn_common,only:dp
 use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
 use sklearn_neighbors,only:kneighbors_classifier
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_distance_metrics,only:distance_metric,get_metric
 use sklearn_parameter_space,only:param,parameter_value
 use sklearn_pipeline,only:pipeline
 use sklearn_feature_composition,only:column_transformer,feature_union
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 implicit none
 type(kneighbors_transformer)::kn
 type(radius_neighbors_transformer)::rn
 type(kneighbors_classifier)::classifier
 type(pipeline)::model,inner,empty_pipeline
 type(column_transformer)::columns,empty_columns
 type(feature_union)::joined,empty_union
 class(grid_search_cv),allocatable::search
 class(*),allocatable::graph
 type(parameter_value)::values(2),value
 real(dp),allocatable::x(:,:),q(:,:),probability(:,:),descriptors(:,:)
 integer,allocatable::target(:),prediction(:)
 integer::family,kind,flavor,which,n,p,m,leaf,status,i,j,dims,nc,truth(1)
 real(dp)::score
 character(16)::algorithm,mode,metric
 character(:),allocatable::prefix,axis,control
 do
  read(*,*,iostat=status)family,kind,flavor,which,n,p,m,algorithm,mode
  if(status/=0)exit
  allocate(x(n,p),q(m,p),target(n))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  do i=1,n;target(i)=3*mod(i-1,3)-4;end do
  model=empty_pipeline;inner=empty_pipeline;columns=empty_columns;joined=empty_union
  dims=p;if(family==2.and.which/=7)dims=2
  select case(which)
  case(0,1);metric='euclidean';axis='metric'
  case(2);metric='minkowski';axis='metric_params'
  case(3,5);metric='seuclidean';axis='metric_params';if(which==5)axis='metric'
  case(4,6);metric='mahalanobis';axis='metric_params';if(which==6)axis='metric'
  case(7);metric='precomputed';axis='p'
  end select
  kn%metric=metric;kn%algorithm=algorithm;kn%mode=mode;kn%n_neighbors=4
  rn%metric=metric;rn%algorithm=algorithm;rn%mode=mode;rn%radius=10
  if(kind==0)then
   allocate(graph,source=kn);control='n_neighbors'
  else
   allocate(graph,source=rn);control='radius'
  end if
  allocate(model%steps(2));model%steps(2)%name='classifier'
  classifier%n_neighbors=2;classifier%metric='precomputed';classifier%weights='uniform'
  allocate(model%steps(2)%model,source=classifier)
  if(family==0)then
   model%steps(1)%name='graph';allocate(model%steps(1)%model,source=graph);prefix='graph__'
  else
   model%steps(1)%name='features';prefix='features__graph__'
   select case(family)
   case(1)
    allocate(inner%steps(1));inner%steps(1)%name='graph';allocate(inner%steps(1)%model,source=graph)
    allocate(model%steps(1)%model,source=inner)
   case(2)
    allocate(columns%transformers(1));columns%transformers(1)%name='graph';columns%sparse_threshold=1
    columns%transformers(1)%columns=[1,3]
    if(which==7)columns%transformers(1)%columns=[(j,j=1,p)]
    allocate(columns%transformers(1)%model,source=graph);allocate(model%steps(1)%model,source=columns)
   case(3)
    allocate(joined%transformer_list(1));joined%transformer_list(1)%name='graph'
    allocate(joined%transformer_list(1)%model,source=graph);allocate(model%steps(1)%model,source=joined)
   end select
  end if
  if(flavor==0)then
   allocate(grid_search_cv::search)
  else
   allocate(randomized_search_cv::search)
   select type(search)
   type is(randomized_search_cv);search%n_iter=7;search%random_state=42
   end select
  end if
  allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(4))
  search%param_grid(1)%axes(1)%name=prefix//control
  if(kind==0)then
   search%param_grid(1)%axes(1)%values=[param(2),param(4)]
  else
   search%param_grid(1)%axes(1)%values=[param(10._dp),param(100._dp)]
  end if
  search%param_grid(1)%axes(2)%name=prefix//'leaf_size'
  search%param_grid(1)%axes(2)%values=[param(2),param(5)]
  do i=1,2;values(i)=metric_value(which,dims,i);end do
  search%param_grid(1)%axes(3)%name=prefix//axis;search%param_grid(1)%axes(3)%values=values
  search%param_grid(1)%axes(4)%name='classifier__weights'
  search%param_grid(1)%axes(4)%values=[param('uniform'),param('distance')]
  search%cv=3;search%scoring='accuracy';search%return_train_score=.true.
  call search%fit(x,target)
  nc=size(search%cv_results_%params);allocate(descriptors(nc,4))
  do i=1,nc
   value=search%cv_results_%params(i)%get(prefix//control);descriptors(i,1)=value%as_real()
   value=search%cv_results_%params(i)%get(prefix//'leaf_size');descriptors(i,2)=value%as_integer()
   value=search%cv_results_%params(i)%get(prefix//axis);descriptors(i,3)=signature(value,dims)
   value=search%cv_results_%params(i)%get('classifier__weights');descriptors(i,4)=0
   if(value%as_text()=='distance')descriptors(i,4)=1
  end do
  prediction=search%predict_class_mutable(q);probability=search%predict_proba_mutable(q)
  write(*,'(*(i0,1x))')nc,search%n_splits_,search%best_index_,shape(probability)
  write(*,'(*(es26.17e3,1x))')transpose(descriptors)
  write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(:,1)
  write(*,'(*(es26.17e3,1x))')search%cv_results_%std_test_score(:,1)
  write(*,'(*(i0,1x))')search%cv_results_%rank_test_score(:,1)
  write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_train_score(:,1)
  write(*,'(*(es26.17e3,1x))')search%cv_results_%std_train_score(:,1)
  write(*,'(*(es26.17e3,1x))')transpose(search%cv_results_%split_test_score(:,:,1))
  write(*,'(*(es26.17e3,1x))')transpose(search%cv_results_%split_train_score(:,:,1))
  write(*,'(es26.17e3)')search%best_score_
  write(*,'(*(i0,1x))')prediction
  write(*,'(*(i0,1x))')search%classes_
  write(*,'(*(es26.17e3,1x))')transpose(probability)
  deallocate(x,q,target,graph,search,descriptors,prediction,probability)
 end do
contains
 function metric_value(which,features,variant)result(value)
  integer,intent(in)::which,features,variant
  type(parameter_value)::value
  type(neighbor_metric_parameters)::params
  real(dp)::variance(features),precision(features,features),weights(features)
  integer::j
  variance=[(1._dp+.25_dp*j*variant,j=1,features)];weights=[(.5_dp+.25_dp*j*variant,j=1,features)]
  precision=0
  do j=1,features;precision(j,j)=1/variance(j);end do
  if(features>1)then
   precision(1,2)=.02_dp;precision(2,1)=.02_dp
  end if
  select case(which)
  case(0)
   if(variant==1)then;value=param('euclidean');else;value=param('manhattan');end if
  case(1)
   if(variant==1)then;value=param(get_metric('euclidean'));else;value=param(get_metric('manhattan'));end if
  case(2);params%p=real(variant+1,dp);params%w=weights;value=param(params)
  case(3);params%v=variance;value=param(params)
  case(4);params%vi=precision;value=param(params)
  case(5);value=param(get_metric('seuclidean',v=variance))
  case(6);value=param(get_metric('mahalanobis',vi=precision))
  case(7);value=param(real(variant,dp))
  end select
 end function
 function signature(value,features)result(number)
  type(parameter_value),intent(in)::value
  integer,intent(in)::features
  real(dp)::number,points(2,features)
  real(dp),allocatable::distances(:,:)
  type(distance_metric)::metric
  type(neighbor_metric_parameters)::params
  number=0
  select case(value%kind)
  case(1,2);number=value%as_real()
  case(4);if(value%as_text()=='manhattan')number=1
  case(9)
   metric=value%as_distance_metric();points(1,:)=0;points(2,:)=1
   distances=metric%pairwise(points);number=distances(1,2)
  case(10)
   params=value%as_neighbor_metric_parameters()
   if(allocated(params%p))number=number+params%p
   if(allocated(params%w))number=number+sum(params%w)
   if(allocated(params%v))number=number+sum(params%v)
   if(allocated(params%vi))number=number+sum(params%vi)
  end select
 end function
end program
