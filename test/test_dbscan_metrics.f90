program test_dbscan_metrics
 use sklearn_common,only:dp,require
 use sklearn_dbscan,only:dbscan,dbscan_result
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params,reset_search_clone
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 implicit none
 type(dbscan)::model,empty
 type(dbscan_result)::result
 type(csr_matrix)::sparse
 type(parameter_set)::settings
 type(grid_search_cv)::grid
 type(randomized_search_cv)::random
 real(dp)::x(18,2)
 integer::i
 character(32)::guard
 do i=1,18;x(i,:)=[real((i-1)/3,dp)*3,real(mod(i-1,3),dp)/10];end do
 model%eps=.5_dp;model%min_samples=2;model%leaf_size=2
 call get_command_argument(1,guard)
 select case(guard)
 case('p_none');model%metric='minkowski';model%p_none=.true.;call model%fit(x);error stop 'None accepted'
 case('kd_callback');model%metric_function=>distance;model%algorithm='kd_tree';call model%fit(x);error stop 'KD callback accepted'
 case('callback_keywords');model%metric_function=>distance;model%metric_params%p=2;call model%fit(x);error stop 'callback keywords accepted'
 end select
 model%metric='seuclidean';model%metric_params%v=[1._dp,4._dp]
 call model%fit(x);call require(size(model%core_sample_indices_)==18.and.maxval(model%labels_)==5,'SEuclidean clusters')
 result=dbscan(x,eps=.5_dp,min_samples=2,metric='seuclidean',metric_params=model%metric_params)
 call require(all(result%labels==model%labels_),'functional named parameters')
 call reset_search_clone(model)
 call require(allocated(model%metric_params%v).and..not.allocated(model%labels_),'clone keeps metric parameters and drops state')
 model=empty;model%eps=.5_dp;model%min_samples=2;model%metric_function=>distance
 call model%fit(x);call require(model%fit_method_=='ball_tree','dense auto callback tree')
 sparse=csr_from_dense(x);call model%fit(sparse)
 call require(model%fit_method_=='brute'.and.size(model%core_sample_indices_)==18,'CSR callback fallback')
 result=dbscan(sparse,eps=.5_dp,min_samples=2,distance=distance)
 call require(all(result%labels==model%labels_),'functional CSR callback')
 call reset_search_clone(model);call require(associated(model%metric_function).and..not.allocated(model%labels_),'clone keeps callable')
 allocate(settings%items(1));settings%items(1)%name='metric';settings%items(1)%value=param('euclidean')
 call set_search_params(model,settings);call require(.not.associated(model%metric_function),'text metric clears callable')
 settings%items(1)%value=param(distance);call set_search_params(model,settings)
 call require(associated(model%metric_function),'typed callback')
 settings%items(1)%name='p';settings%items(1)%value=param();call set_search_params(model,settings)
 call require(model%p_none,'typed None')
 allocate(grid%estimator,source=model);allocate(grid%param_grid(1));allocate(grid%param_grid(1)%axes(1))
 grid%param_grid(1)%axes(1)%name='eps';grid%param_grid(1)%axes(1)%values=[param(.05_dp),param(.5_dp)]
 grid%cv=3;grid%scorer_func=>score;call grid%fit(x)
 call require(grid%best_index_==2,'target-free DBSCAN search with explicit scorer')
 allocate(random%estimator,source=model);random%param_grid=grid%param_grid;random%n_iter=2;random%cv=3;random%scorer_func=>score
 call random%fit(x);call require(random%best_score_==grid%best_score_,'randomized exhaustive callback search')
 print *,'DBSCAN metric parameters, callable CSR, clone and searches PASS'
contains
 function distance(x,y)result(v)
  real(dp),intent(in)::x(:),y(:)
  real(dp)::v
  v=sqrt(sum((x-y)**2))
 end function
 function score(model,x,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp)::v
  v=0
  select type(model)
  type is(dbscan);v=real(size(model%core_sample_indices_),dp)
  end select
 end function
end program

