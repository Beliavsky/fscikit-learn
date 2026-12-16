program test_optics_callables
 use sklearn_common,only:dp,require
 use sklearn_optics,only:optics,optics_graph_result,compute_optics_graph
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,reset_search_clone,search_pairwise
 use sklearn_pairwise_protocol,only:component_pairwise
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 use sklearn_pipeline,only:pipeline
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 use,intrinsic::ieee_exceptions
 implicit none
 type(optics)::model
 type(optics_graph_result)::graph
 type(csr_matrix)::sparse
 type(parameter_set)::settings
 type(pipeline)::chain
 type(grid_search_cv)::grid
 type(randomized_search_cv)::random
 real(dp)::x(18,2)
 integer::i
 logical::flags(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),after_modes(size(ieee_all))
 character(32)::guard
 call get_command_argument(1,guard)
 if(guard=='memory')then;call memory_case();stop;end if
 do i=1,18;x(i,:)=[real((i-1)/3,dp)*3,real(mod(i-1,3),dp)/10];end do
 model%metric='precomputed';model%metric_function=>distance;model%min_samples=2;model%leaf_size=2
 select case(guard)
 case('kd_dense');model%algorithm='kd_tree';call model%fit(x);error stop 'KD callback accepted'
 case('kd_csr');model%algorithm='kd_tree';sparse=csr_from_dense(x);call model%fit(sparse);error stop 'sparse KD callback accepted'
 case('keywords');model%metric_params%p=2;call model%fit(x);error stop 'callback keyword parameters accepted'
 end select
 call require(.not.search_pairwise(model).and..not.component_pairwise(model),'callback overrides precomputed pairwise tag')
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 call model%fit(x)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'callback fit preserves IEEE state')
 graph=compute_optics_graph(x,2,distance=distance,algorithm='auto',leaf_size=2)
 call require(all(graph%ordering==model%ordering_).and.all(graph%core_distances==model%core_distances_),'dense callback estimator/graph agreement')
 sparse=csr_from_dense(x);call model%fit(sparse)
 graph=compute_optics_graph(sparse,2,distance=distance)
 call require(all(graph%ordering==model%ordering_).and.all(graph%core_distances==model%core_distances_),'CSR callback estimator/graph agreement')
 call require(maxval(abs(model%core_distances_-.1_dp))<1.e-14_dp,'CSR callback core distances match the analytic groups')
 call require(model%n_core_batches_==1.and.model%core_batch_rows_==18,'CSR callback core diagnostics')
 call reset_search_clone(model)
 call require(associated(model%metric_function).and..not.allocated(model%ordering_),'clone keeps callback and clears graph')
 allocate(settings%items(1));settings%items(1)%name='metric';settings%items(1)%value=param('euclidean')
 call set_search_params(model,settings);call require(.not.associated(model%metric_function),'text metric clears callable')
 settings%items(1)%value=param(distance);call set_search_params(model,settings)
 call require(associated(model%metric_function),'typed callback metric')
 model%metric='precomputed'
 allocate(chain%steps(1));chain%steps(1)%name='cluster';allocate(chain%steps(1)%model,source=model)
 call reset_search_clone(chain)
 model%cluster_method='dbscan';model%max_eps=.5_dp
 allocate(grid%estimator,source=model);allocate(grid%param_grid(1));allocate(grid%param_grid(1)%axes(2))
 grid%param_grid(1)%axes(1)%name='eps';grid%param_grid(1)%axes(1)%values=[param(.01_dp),param(.5_dp)]
 grid%param_grid(1)%axes(2)%name='metric';grid%param_grid(1)%axes(2)%values=[param(distance),param(positive)]
 grid%cv=3;grid%scorer_func=>score;call grid%fit(x)
 call require(grid%best_index_==3,'bare callback OPTICS custom-scored search')
 deallocate(chain%steps(1)%model);allocate(chain%steps(1)%model,source=model)
 allocate(random%estimator,source=chain);random%param_grid=grid%param_grid;random%param_grid(1)%axes(1)%name='cluster__eps'
 random%param_grid(1)%axes(2)%name='cluster__metric'
 random%n_iter=4;random%cv=3;random%scorer_func=>score;call random%fit(x)
 call require(random%best_score_==grid%best_score_,'nested randomized callback OPTICS search')
 print *,'OPTICS callbacks, CSR graphs, clones, tags, IEEE and searches PASS'
contains
 function distance(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  real(dp)::v,d
  integer::j
  v=0
  do j=1,size(a);d=a(j)-b(j);v=v+d*d;end do
  v=sqrt(v)
 end function
 recursive function score(model,x,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp)::v
  v=0
  select type(model)
  type is(optics);v=real(count(model%labels_>=0),dp)
  type is(pipeline);v=score(model%steps(size(model%steps))%model,x,yr,yi)
  end select
 end function
 function positive(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  real(dp)::v
  v=1+distance(a,b)
 end function
 subroutine memory_case()
  integer,parameter::n=4000
  type(optics)::large
  type(csr_matrix)::features
  integer::i
  features%n_rows=n;features%n_cols=2;features%indptr=[(i,i=1,n+1)]
  allocate(features%indices(n));features%indices=1
  features%data=[(real(i,dp)/n,i=1,n)]
  large%min_samples=n;large%metric_function=>positive;large%max_eps=0;large%working_memory=1
  call large%fit(features)
  call require(large%core_batch_rows_==16.and.large%n_core_batches_==250,'bounded callback core batches')
  call require(all(large%labels_==-1),'positive-diagonal callback graph is unreachable')
  print *,'CSR callback OPTICS bounded core buffers PASS'
 end subroutine
end program
