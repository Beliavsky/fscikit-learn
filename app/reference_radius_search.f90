program reference_radius_search
 use sklearn_common,only:dp
 use sklearn_neighbors,only:radius_neighbors_classifier,radius_neighbors_regressor
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_distance_metrics,only:distance_metric,get_metric
 use sklearn_parameter_space,only:parameter_value,param
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 use sklearn_pipeline,only:pipeline
 implicit none
 type(radius_neighbors_classifier)::c,empty_c
 type(radius_neighbors_regressor)::r,empty_r
 type(pipeline)::model,inner,empty_pipeline
 class(*),allocatable::base
 class(grid_search_cv),allocatable::search
 type(parameter_value)::value
 real(dp),allocatable::x(:,:),q(:,:),yr(:),prediction(:),probability(:,:),descriptors(:,:)
 integer,allocatable::yc(:),labels(:)
 integer::task,family,flavor,which,n,p,m,status,i,j,nc,method
 character(16)::metric,algorithm
 character(:),allocatable::prefix,axis
 do
  read(*,*,iostat=status)task,family,flavor,which,n,p,m,algorithm
  if(status/=0)exit
  allocate(x(n,p),q(m,p),yr(n),yc(n))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  read(*,*)yr;read(*,*)yc
  c=empty_c;r=empty_r;model=empty_pipeline;inner=empty_pipeline
  select case(which)
  case(0,1);metric='euclidean';axis='metric'
  case(2);metric='minkowski';axis='metric_params'
  case(3,5);metric='seuclidean';axis='metric_params';if(which==5)axis='metric'
  case(4,6);metric='mahalanobis';axis='metric_params';if(which==6)axis='metric'
  case(7);metric='precomputed';axis='p'
  end select
  c%metric=metric;c%algorithm=algorithm;r%metric=metric;r%algorithm=algorithm;c%outlier_mode='most_frequent'
  if(task==0)then;allocate(base,source=c);else;allocate(base,source=r);end if
  prefix=''
  if(family==1)then
   allocate(inner%steps(1));inner%steps(1)%name='model';allocate(inner%steps(1)%model,source=base)
   allocate(model%steps(1));model%steps(1)%name='predictor';allocate(model%steps(1)%model,source=inner)
   deallocate(base);allocate(base,source=model);prefix='predictor__model__'
  end if
  if(flavor==0)then;allocate(grid_search_cv::search)
  else
   allocate(randomized_search_cv::search)
   select type(search)
   type is(randomized_search_cv);search%n_iter=7;search%random_state=42
   end select
  end if
  allocate(search%estimator,source=base);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(5))
  search%param_grid(1)%axes(1)%name=prefix//'radius';search%param_grid(1)%axes(1)%values=[param(2._dp),param(20._dp)]
  search%param_grid(1)%axes(2)%name=prefix//'leaf_size';search%param_grid(1)%axes(2)%values=[param(2),param(5)]
  search%param_grid(1)%axes(3)%name=prefix//axis
  search%param_grid(1)%axes(3)%values=[metric_value(which,p,1),metric_value(which,p,2)]
  search%param_grid(1)%axes(4)%name=prefix//'weights';search%param_grid(1)%axes(4)%values=[param('uniform'),param('distance')]
  search%param_grid(1)%axes(5)%name=prefix//'algorithm';search%param_grid(1)%axes(5)%values=[param(trim(algorithm))]
  search%cv=3;search%return_train_score=.true.
  if(task==0)then
   search%scoring='accuracy';call search%fit(x,yc)
   labels=search%predict_class_mutable(q);prediction=real(labels,dp);probability=search%predict_proba_mutable(q)
  else
   search%scoring='neg_mean_squared_error';call search%fit(x,yr)
   prediction=search%predict_mutable(q);allocate(probability(m,0))
  end if
  nc=size(search%cv_results_%params);allocate(descriptors(nc,4))
  do i=1,nc
   value=search%cv_results_%params(i)%get(prefix//'radius');descriptors(i,1)=value%as_real()
   value=search%cv_results_%params(i)%get(prefix//'leaf_size');descriptors(i,2)=value%as_integer()
   value=search%cv_results_%params(i)%get(prefix//axis);descriptors(i,3)=signature(value,p)
   value=search%cv_results_%params(i)%get(prefix//'weights');descriptors(i,4)=0
   if(value%as_text()=='distance')descriptors(i,4)=1
  end do
  method=fitted_method(search%best_estimator_)
  write(*,'(*(i0,1x))')nc,search%n_splits_,search%best_index_,method,shape(probability)
  write(*,'(*(es26.17e3,1x))')transpose(descriptors)
  write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(:,1)
  write(*,'(*(es26.17e3,1x))')search%cv_results_%std_test_score(:,1)
  write(*,'(*(i0,1x))')search%cv_results_%rank_test_score(:,1)
  write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_train_score(:,1)
  write(*,'(*(es26.17e3,1x))')search%cv_results_%std_train_score(:,1)
  write(*,'(*(es26.17e3,1x))')transpose(search%cv_results_%split_test_score(:,:,1))
  write(*,'(*(es26.17e3,1x))')transpose(search%cv_results_%split_train_score(:,:,1))
  write(*,'(es26.17e3)')search%best_score_
  write(*,'(*(es26.17e3,1x))')prediction
  if(task==0)then;write(*,'(*(i0,1x))')search%classes_;else;write(*,'(a)')'';end if
  write(*,'(*(es26.17e3,1x))')transpose(probability)
  deallocate(x,q,yr,yc,base,search,descriptors,prediction,probability)
  if(allocated(labels))deallocate(labels)
 end do
contains
 recursive integer function fitted_method(model)result(code)
  class(*),intent(in)::model
  character(16)::name
  code=0
  select type(model)
  type is(radius_neighbors_classifier);name=model%fit_method_
  type is(radius_neighbors_regressor);name=model%fit_method_
  type is(pipeline);code=fitted_method(model%steps(size(model%steps))%model);return
  end select
  if(name=='kd_tree')code=1
  if(name=='ball_tree')code=2
 end function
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
