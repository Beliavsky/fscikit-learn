program test_optics_metrics
 use sklearn_common,only:dp,require
 use sklearn_optics,only:optics,compute_optics_graph,optics_graph_result
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_parameter_space,only:param,parameter_set
 use sklearn_search_adapters,only:set_search_params,reset_search_clone
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use,intrinsic::ieee_exceptions
 implicit none
 type(optics)::model,empty
 type(optics_graph_result)::graph
 type(parameter_set)::settings
 type(grid_search_cv)::grid
 type(randomized_search_cv)::random
 type(csr_matrix)::sparse
 real(dp)::x(18,2)
 integer::i
 logical::flags(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),after_modes(size(ieee_all))
 character(32)::guard
 do i=1,18;x(i,:)=[real((i-1)/3,dp)*3,real(mod(i-1,3),dp)/10];end do
 model%min_samples=2;model%metric='seuclidean';model%metric_params%v=[1._dp,4._dp];model%leaf_size=2
 call get_command_argument(1,guard)
 select case(guard)
 case('kd_metric');model%algorithm='kd_tree';call model%fit(x);error stop 'KD metric accepted'
 case('leaf');model%leaf_size=0;call model%fit(x);error stop 'invalid leaf accepted'
 case('variance');model%metric_params%v=[1._dp];call model%fit(x);error stop 'bad variance accepted'
 case('callback_kd');graph=compute_optics_graph(x,2,distance=distance,algorithm='kd_tree');error stop 'KD callback accepted'
 case('eps_sentinel','sample_sentinel','cluster_zero','cluster_sentinel')
  allocate(settings%items(1))
  select case(guard)
  case('eps_sentinel');settings%items(1)%name='eps';settings%items(1)%value=param(-1._dp)
  case('sample_sentinel');settings%items(1)%name='min_samples';settings%items(1)%value=param(-1._dp)
  case('cluster_zero');settings%items(1)%name='min_cluster_size';settings%items(1)%value=param(0)
  case('cluster_sentinel');settings%items(1)%name='min_cluster_size';settings%items(1)%value=param(-1._dp)
  end select
  call set_search_params(model,settings);error stop 'typed invalid sentinel accepted'

 end select
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 call model%fit(x)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'OPTICS preserves IEEE flags and modes')
 graph=compute_optics_graph(x,2,metric='seuclidean',metric_params=model%metric_params,algorithm='ball_tree',leaf_size=2)
 call require(all(graph%ordering==model%ordering_).and.all(graph%core_distances==model%core_distances_),'estimator and named graph agreement')
 graph=compute_optics_graph(x,.12_dp,metric='seuclidean',metric_params=model%metric_params)
 call require(graph%min_samples==2,'fraction overload forwards metric parameters')
 call require(model%core_batch_rows_==0.and.model%n_core_batches_==0,'dense graph keeps CSR-only diagnostics clear')
 call reset_search_clone(model)
 call require(allocated(model%metric_params%v).and.model%leaf_size==2.and..not.allocated(model%ordering_),'clone preserves constructor and clears graph')
 model=empty;model%min_samples=2;model%metric='euclidean';model%algorithm='brute';sparse=csr_from_dense(x)
 call model%fit(sparse);graph=compute_optics_graph(sparse,.12_dp,metric='euclidean',algorithm='brute',leaf_size=2)
 call require(all(graph%ordering==model%ordering_),'CSR fraction forwards backend controls')
 graph=compute_optics_graph(x,2,distance=distance,algorithm='brute')
 call require(size(graph%ordering)==18,'callback brute backend')
 allocate(settings%items(1));settings%items(1)%name='min_samples';settings%items(1)%value=param(.2_dp)
 call set_search_params(model,settings);call require(model%min_samples_fraction==.2_dp,'typed fraction')
 settings%items(1)%value=param(2);call set_search_params(model,settings)
 call require(model%min_samples_fraction==-1.and.model%min_samples==2,'typed integer resets fraction')
 model%cluster_method='dbscan';model%max_eps=.5_dp
 allocate(grid%estimator,source=model);allocate(grid%param_grid(1));allocate(grid%param_grid(1)%axes(1))
 grid%param_grid(1)%axes(1)%name='eps';grid%param_grid(1)%axes(1)%values=[param(.01_dp),param(.5_dp)]
 grid%cv=3;grid%scorer_func=>score;call grid%fit(x)
 call require(grid%best_index_==2,'target-free OPTICS search with custom scorer')
 allocate(random%estimator,source=model);random%param_grid=grid%param_grid;random%n_iter=2;random%cv=3;random%scorer_func=>score
 call random%fit(x);call require(random%best_score_==grid%best_score_,'randomized exhaustive OPTICS search')
 print *,'OPTICS metrics, backend controls, clones, IEEE and searches PASS'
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
  type is(optics);v=real(count(model%labels_>=0),dp)
  end select
 end function
end program
