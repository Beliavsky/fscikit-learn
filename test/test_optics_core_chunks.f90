program test_optics_core_chunks
  use sklearn_optics,only:optics,optics_graph_result,compute_optics_graph
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_next_after,ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_finite
  implicit none
  type(optics)::model,copy
  type(optics_graph_result)::graph,full
  type(csr_matrix)::x,saved
  real(dp)::a(7,1),budget
  character(40)::mode
  integer,allocatable::labels(:)
  call get_command_argument(1,mode)
  if(mode=='memory_core')then
    call memory_core();stop
  end if
  a(:,1)=[0._dp,.1_dp,.2_dp,5._dp,5.1_dp,5.2_dp,20._dp]
  x=csr_from_dense(a);saved=x;model%metric='euclidean';model%min_samples=2
  model%cluster_method='dbscan';model%max_eps=1;model%eps=.3_dp
  if(len_trim(mode)>0)then
    select case(trim(mode))
    case('budget_nan');model%working_memory=ieee_value(0._dp,ieee_quiet_nan)
    case('budget_inf');model%working_memory=ieee_value(0._dp,ieee_positive_inf)
    case('budget_overflow');model%working_memory=huge(1._dp)
    case default;error stop 'unknown OPTICS core budget guard'
    end select
    call model%fit(x)
    error stop 'OPTICS core budget guard accepted input'
  end if
  model%working_memory=0;labels=model%fit_predict(x)
  call require(all(labels==[0,0,0,1,1,1,-1]),'one-row OPTICS batches preserve graph extraction')
  call require(model%core_batch_rows_==1.and.model%n_core_batches_==7,'one-row core batch diagnostics')
  call require(model%core_memory_exceeded_,'budget shortfall replaces Source warning')
  copy=model;model%working_memory=1024;call model%fit(x)
  call require(model%core_batch_rows_==7.and.model%n_core_batches_==1,'default full core batch')
  call require(.not.model%core_memory_exceeded_,'successful core budget clears shortfall')
  call require(all(model%labels_==copy%labels_),'core chunking preserves fitted results')
  budget=64._dp/1048576._dp
  full=compute_optics_graph(x,2,1._dp,'euclidean',working_memory=1024._dp)
  graph=compute_optics_graph(x,2,1._dp,'euclidean',working_memory=ieee_next_after(budget,0._dp))
  call require(graph%core_batch_rows==1,'floor division below an exact core-row boundary')
  graph=compute_optics_graph(x,2,1._dp,'euclidean',working_memory=budget)
  call require(graph%core_batch_rows==2.and.graph%core_batches==4,'exact core-row budget and final short batch')
  call require(all(graph%ordering==full%ordering).and.all(graph%predecessor==full%predecessor), &
    'functional core chunks preserve exact graph indices')
  graph=compute_optics_graph(x,0._dp,1._dp,'euclidean',working_memory=-1._dp)
  call require(graph%core_batch_rows==1.and.graph%core_memory_exceeded,'finite negative memory follows Source clamp')
  call require(all(x%data==saved%data).and.all(x%indptr==saved%indptr).and. &
    all(x%indices==saved%indices),'batched core queries preserve caller CSR storage')
  call model%fit(a)
  call require(model%core_batch_rows_==0.and.model%n_core_batches_==0,'dense row-provider refit resets CSR diagnostics')
  print *,'OPTICS core budgets, row boundaries, short batches, refits and graph identity passed'
contains
  subroutine memory_core()
    integer,parameter::n=4000
    type(optics)::large
    type(csr_matrix)::features
    integer::i
    features%n_rows=n;features%n_cols=n;features%indptr=[(i,i=1,n+1)]
    features%indices=[(i,i=1,n)];features%data=spread(1._dp,1,n)
    large%min_samples=n;large%metric='euclidean';large%max_eps=0;large%working_memory=1
    call large%fit(features)
    call require(all(large%labels_==-1).and.all(.not.ieee_is_finite(large%core_distances_)), &
      'large-neighbor core graph remains all unreachable')
    call require(large%core_batch_rows_==16.and.large%n_core_batches_==250,'bounded large-neighbor batches')
    print *,'4000 samples x 4000 neighbors passed with 1 MiB core budget without full core buffers'
  end subroutine
end program
