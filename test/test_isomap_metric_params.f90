program test_isomap_metric_params
 use sklearn_common,only:dp,require
 use sklearn_manifold,only:isomap,neighbor_metric_parameters
 use sklearn_sparse,only:csr_from_dense,csr_from_arrays,csr_matrix
 use sklearn_feature_composition,only:clone_model
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params
 use sklearn_pipeline,only:pipeline
 use sklearn_search,only:grid_search_cv
 implicit none
 type(isomap)::model
 type(csr_matrix)::wide
 type(neighbor_metric_parameters)::params
 type(parameter_set)::settings
 type(pipeline)::pipe
 type(grid_search_cv)::search
 class(*),allocatable::copy
 real(dp)::x(24,3),q(4,3)
 real(dp),allocatable::z(:,:),expected(:,:)
 integer::i
 character(32)::guard
 call get_command_argument(1,guard)
 if(guard=='memory')then
  wide=csr_from_arrays(64,200000,[(i,i=1,65)],[(i,i=1,64)],[(1._dp,i=1,64)])
  model%n_neighbors=4;model%eigen_solver='dense';model%metric_params%p=1
  call model%fit(wide);z=model%transform(wide)
  call require(all(shape(z)==[64,2]),'parameterized wide CSR fit/query shape')
  print *,'parameterized Isomap without dense feature table';stop
 end if
 do i=1,24;x(i,:)=[sin(.31_dp*i),cos(.17_dp*i),.1_dp*i];end do;q=x(:4,:)+.003_dp
 model%n_neighbors=4;model%eigen_solver='dense';model%metric_params%p=3;model%metric_params%w=[1._dp,2._dp,.5_dp]
 call model%fit(x);call require(model%neighbors_method_=='ball_tree','weighted Minkowski auto selects BallTree')
 expected=model%transform(q);model%metric_params%w=-1;model%metric_params%p=7;z=model%transform(q)
 call require(maxval(abs(z-expected))<1.e-12_dp,'fitted parameter ownership survives constructor changes')
 call clone_model(model,copy)
 select type(copy)
 type is(isomap)
  call require(all(copy%metric_params%w==-1).and..not.allocated(copy%embedding_),'clone preserves typed constructor parameters and clears fit')
 end select
 model%metric_params=neighbor_metric_parameters();model%metric_params%p=1
 call model%fit(csr_from_dense(x));z=model%transform(csr_from_dense(q))
 call require(all(shape(z)==[4,2]).and.model%neighbors_method_=='brute','CSR effective Manhattan parameter override')
 allocate(settings%items(1));settings%items(1)%name='metric_params';settings%items(1)%value=param()
 call set_search_params(model,settings);call require(.not.model%metric_params%configured(),'typed None clears metric_params')
 params%p=3;params%w=[1._dp,2._dp,.5_dp]
 settings%items(1)%value=param(params);call set_search_params(model,settings)
 allocate(pipe%steps(1));pipe%steps(1)%name='map';allocate(pipe%steps(1)%model,source=model)
 allocate(search%estimator,source=pipe);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='map__metric_params';search%param_grid(1)%axes(1)%values=[param(params)]
 search%cv=3;search%scorer_func=>score;call search%fit(x);z=search%transform(q)
 call require(all(shape(z)==[4,2]),'typed metric parameter search')
 print *,'Isomap metric parameters, fitted snapshots, clones and search PASS'
contains
 real(dp)function score(model,x,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=-1
 end function
end program
