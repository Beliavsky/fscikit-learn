program reference_tsne_metric_params
 use sklearn_common,only:dp
 use sklearn_tsne,only:tsne
 use sklearn_neighbors,only:neighbor_metric_parameters
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf
 use sklearn_pipeline,only:pipeline
 use sklearn_sparse,only:csr_from_dense
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 implicit none
 type(tsne)::model,empty
 type(pipeline)::pipe,inner,empty_pipe
 type(parameter_set)::settings
 type(composition_matrix)::mapped
 class(grid_search_cv),allocatable::search
 real(dp),allocatable::x(:,:),z(:,:)
 integer::n,p,family,storage,metric,method,control,i,ios
 character(:),allocatable::prefix
 allocate(settings%items(1));settings%items(1)%name='metric_params'
 do
  read(*,*,iostat=ios)n,p,family,storage,metric,method,control
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  model=empty;model%random_state=42;model%perplexity=2.5_dp;model%early_exaggeration=1
  model%learning_rate=.1_dp;model%min_grad_norm=1;model%max_iter=300;model%init='random'
  if(control==1)model%min_grad_norm=0
  model%method='exact';if(method==1)model%method='barnes_hut'
  model%metric='minkowski'
  if(metric==7)model%metric='seuclidean'
  if(metric==8.or.metric==9)model%metric='mahalanobis'
  settings%items(1)%value=param(parameters(metric,p))
  call set_search_params(model,settings)
  pipe=empty_pipe;inner=empty_pipe;allocate(pipe%steps(1));pipe%steps(1)%name='tsne'
  if(family==2)then
   allocate(inner%steps(1));inner%steps(1)%name='tsne';allocate(inner%steps(1)%model,source=model)
   allocate(pipe%steps(1)%model,source=inner)
  else;allocate(pipe%steps(1)%model,source=model);end if
  if(family>=3)then
   if(family==3)then;allocate(grid_search_cv::search);allocate(search%estimator,source=model);prefix=''
   else
    allocate(randomized_search_cv::search)
    select type(search);type is(randomized_search_cv);search%n_iter=3;search%random_state=31;end select
    allocate(search%estimator,source=pipe);prefix='tsne__'
   end if
   search%cv=3;search%scorer_func=>score;allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
   search%param_grid(1)%axes(1)%name=prefix//'metric_params'
   search%param_grid(1)%axes(1)%values=[param(parameters(1,p)),param(parameters(3,p))]
   search%param_grid(1)%axes(2)%name=prefix//'n_components';search%param_grid(1)%axes(2)%values=[param(1),param(2)]
   call search%fit(x);call report(search%best_estimator_)
   write(*,'(*(es26.17e3,1x))')search%cv_results_%mean_test_score(:,1)
   write(*,'(*(i0,1x))')search%cv_results_%rank_test_score(:,1)
   write(*,'(i0,1x,es26.17e3)')search%best_index_-1,search%best_score_;deallocate(search)
  else
   if(family==0)then
    if(storage==0)then;z=model%fit_transform(x);else;z=model%fit_transform(csr_from_dense(x));end if
    call report(model)
   else
    if(storage==0)then;z=pipe%fit_transform(x);else;mapped=pipe%fit_transform_mixed(csr_from_dense(x));z=mapped%to_dense();end if
    call report(pipe)
   end if
   write(*,*);write(*,*);write(*,*)
  end if
  deallocate(x)
 end do
contains
 function parameters(which,p)result(params)
  integer,intent(in)::which,p
  type(neighbor_metric_parameters)::params
  integer::j
  select case(which)
  case(0);params%p=1
  case(1);params%p=2
  case(2);params%p=3
  case(3,4)
   params%p=3;if(which==4)params%p=1
   params%w=[(1._dp+.25_dp*j,j=1,p)]
  case(5);params%p=.5_dp
  case(6);params%p=ieee_value(0._dp,ieee_positive_inf)
  case(7);params%v=[(1._dp+.25_dp*j,j=1,p)]
  case(8,9)
   if(which==8)then
    allocate(params%vi(p,p));params%vi=0
    do j=1,p;params%vi(j,j)=1._dp+.1_dp*j;end do
   else
    allocate(params%covariance(p,p));params%covariance=0
    do j=1,p;params%covariance(j,j)=1._dp/(1._dp+.1_dp*j);end do
   end if
  end select
 end function
 recursive subroutine report(m)
  class(*),intent(in)::m
  select type(m)
  type is(tsne)
   write(*,'(*(i0,1x))')m%n_features_in_,m%n_iter_,size(m%embedding_,2)
   write(*,'(*(es26.17e3,1x))')m%kl_divergence_,m%learning_rate_
   write(*,'(*(es26.17e3,1x))')m%embedding_
  type is(pipeline);call report(m%steps(size(m%steps))%model)
  end select
 end subroutine
 recursive real(dp)function objective(m)result(v)
  class(*),intent(in)::m
  v=-100
  select type(m)
  type is(tsne);v=-real(m%n_components,dp)
  type is(pipeline);v=objective(m%steps(size(m%steps))%model)
  end select
 end function
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=objective(model)
 end function
end program
