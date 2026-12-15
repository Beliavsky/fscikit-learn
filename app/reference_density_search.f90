program reference_density_search
 use sklearn_common,only:dp
 use sklearn_density,only:kernel_density
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_distance_metrics,only:distance_metric,get_metric
 use sklearn_parameter_space,only:parameter_value,param
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 use sklearn_pipeline,only:pipeline
 implicit none
 type(kernel_density)::c,empty_c
 type(pipeline)::model,inner,empty_pipeline
 class(*),allocatable::base
 class(grid_search_cv),allocatable::search
 type(parameter_value)::value
 real(dp),allocatable::x(:,:),q(:,:),weights(:),prediction(:),descriptors(:,:)
 real(dp)::final_width
 integer::task,family,flavor,which,n,p,m,status,i,j,nc,method,nodes
 character(16)::metric,algorithm
 character(:),allocatable::prefix,axis
 do
  read(*,*,iostat=status)task,family,flavor,which,n,p,m,algorithm
  if(status/=0)exit
  allocate(x(n,p),q(m,p),weights(n))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  read(*,*)weights
  c=empty_c;model=empty_pipeline;inner=empty_pipeline
  select case(which)
  case(0,6);metric='euclidean';axis='metric'
  case(1);metric='minkowski';axis='metric_params'
  case(2,5);metric='seuclidean';axis='metric_params'
  case(3);metric='mahalanobis';axis='metric_params'
  case(4);metric='pyfunc';axis='metric_params'
  case(7);metric='haversine';axis='metric'
  end select
  c%metric=metric;c%algorithm=algorithm;allocate(base,source=c)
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
  search%param_grid(1)%axes(1)%name=prefix//'bandwidth';search%param_grid(1)%axes(1)%values=[param(.5_dp),param(1.1_dp)]
  if(which==6)search%param_grid(1)%axes(1)%values=[param('scott'),param('silverman')]
  search%param_grid(1)%axes(2)%name=prefix//'leaf_size';search%param_grid(1)%axes(2)%values=[param(2),param(5)]
  search%param_grid(1)%axes(3)%name=prefix//axis
  search%param_grid(1)%axes(3)%values=[metric_value(which,p,1),metric_value(which,p,2)]
  search%param_grid(1)%axes(4)%name=prefix//'breadth_first';search%param_grid(1)%axes(4)%values=[param(.false.),param(.true.)]
  search%param_grid(1)%axes(5)%name=prefix//'algorithm';search%param_grid(1)%axes(5)%values=[param(trim(algorithm))]
  search%cv=3;search%return_train_score=.true.
  if(task==0)then;call search%fit(x)
  else;call search%fit(x,sample_weight=weights);end if
  prediction=search%score_samples(q)
  nc=size(search%cv_results_%params);allocate(descriptors(nc,4))
  do i=1,nc
   value=search%cv_results_%params(i)%get(prefix//'bandwidth');descriptors(i,1)=signature(value,p)
   value=search%cv_results_%params(i)%get(prefix//'leaf_size');descriptors(i,2)=value%as_integer()
   value=search%cv_results_%params(i)%get(prefix//axis);descriptors(i,3)=signature(value,p)
   value=search%cv_results_%params(i)%get(prefix//'breadth_first');descriptors(i,4)=0
   if(value%as_logical())descriptors(i,4)=1
  end do
  call fitted_info(search%best_estimator_,method,nodes,final_width)
  write(*,'(*(i0,1x))')nc,search%n_splits_,search%best_index_,method,nodes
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
  write(*,'(*(es26.17e3,1x))')final_width,search%score(q)
  deallocate(x,q,weights,base,search,descriptors,prediction)
 end do
contains
 recursive subroutine fitted_info(model,method,nodes,width)
  class(*),intent(in)::model
  integer,intent(out)::method,nodes
  real(dp),intent(out)::width
  select type(model)
  type is(kernel_density)
   method=1;if(model%algorithm_=='ball_tree')method=2
   nodes=model%n_nodes_;width=model%bandwidth_
  type is(pipeline);call fitted_info(model%steps(size(model%steps))%model,method,nodes,width)
  end select
 end subroutine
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
   if(variant==1)then;value=param('euclidean');else;value=param('canberra');end if
  case(1);params%p=real(variant+1,dp);params%w=weights;value=param(params)
  case(2);params%v=variance;value=param(params)
  case(3);params%vi=precision;value=param(params)
  case(4)
   if(variant==1)then;params%func=>callback1;else;params%func=>callback2;end if
   value=param(params)
  case(5)
   value=param();if(variant==2)then;params%v=variance;value=param(params);end if
  case(6)
   if(variant==1)then;value=param('euclidean');else;value=param('manhattan');end if
  case(7)
   if(variant==1)then;value=param('haversine');else;value=param('canberra');end if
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
  case(4)
   select case(value%as_text())
   case('canberra','manhattan');number=1
   case('scott');number=-1
   case('silverman');number=-2
   end select
  case(9)
   metric=value%as_distance_metric();points(1,:)=0;points(2,:)=1
   distances=metric%pairwise(points);number=distances(1,2)
  case(10)
   params=value%as_neighbor_metric_parameters()
   if(allocated(params%p))number=number+params%p
   if(allocated(params%w))number=number+sum(params%w)
   if(allocated(params%v))number=number+sum(params%v)
   if(allocated(params%vi))number=number+sum(params%vi)
   if(associated(params%func))number=params%func(spread(0._dp,1,features),spread(1._dp,1,features))
  end select
 end function
 function callback1(x,y)result(value)
  real(dp),intent(in)::x(:),y(:)
  real(dp)::value
  value=sqrt(sum((x-y)**2))+.125_dp*sum(abs(x-y))
 end function
 function callback2(x,y)result(value)
  real(dp),intent(in)::x(:),y(:)
  real(dp)::value
  value=sqrt(sum((x-y)**2))+.25_dp*sum(abs(x-y))
 end function
end program
