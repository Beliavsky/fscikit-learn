program test_sparse_optics
  use sklearn_optics,only:optics,optics_graph_result,compute_optics_graph
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions,only:ieee_all,ieee_get_flag,ieee_set_flag, &
    ieee_get_halting_mode,ieee_underflow
  implicit none
  type(optics)::model,copy
  type(optics_graph_result)::graph,fraction
  type(csr_matrix)::x,saved
  real(dp)::a(7,1)
  integer,allocatable::labels(:)
  character(40)::mode
  logical::flags(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),after_modes(size(ieee_all))
  call get_command_argument(1,mode)
  if(mode=='memory')then
    call memory_case();stop
  end if
  a(:,1)=[0._dp,.1_dp,.2_dp,5._dp,5.1_dp,5.2_dp,20._dp]
  x=csr_from_dense(a);saved=x;model%metric='euclidean';model%min_samples=2
  model%cluster_method='dbscan';model%max_eps=1;model%eps=.3_dp
  if(len_trim(mode)>0)then
    select case(trim(mode))
    case('samples');model%min_samples=8;call model%fit(x)
    case('radius');model%max_eps=-1;call model%fit(x)
    case('eps');model%eps=2;call model%fit(x)
    case('xi');model%xi=-1;call model%fit(x)
    case('xi_one');model%xi=1;model%cluster_method='xi';call model%fit(x)
    case('method');model%cluster_method='bad';call model%fit(x)
    case('nonfinite');x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
    case('minkowski_update');model%metric='minkowski';call model%fit(x)
    case('sparse_metric');model%metric='chebyshev';call model%fit(x)
    case('fraction');graph=compute_optics_graph(x,-.1_dp,metric='euclidean')
    case('precomputed_shape');model%metric='precomputed';call model%fit(x)
    case('precomputed_short')
      x=csr_from_arrays(3,3,[1,2,3,4],[1,2,3],[0._dp,0._dp,0._dp]);model%metric='precomputed'
      call model%fit(x)
    case('precomputed_negative')
      x=csr_from_arrays(3,3,[1,4,7,10],[1,2,3,1,2,3,1,2,3], &
        [0._dp,-1._dp,2._dp,1._dp,0._dp,1._dp,2._dp,1._dp,0._dp])
      model%metric='precomputed';call model%fit(x)
    case default;error stop 'unknown sparse OPTICS guard'
    end select
    error stop 'sparse OPTICS guard accepted input'
  end if
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  labels=model%fit_predict(x)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.after_modes), &
    'CSR OPTICS restores caller IEEE flags and halting modes')
  call require(all(labels==[0,0,0,1,1,1,-1]),'CSR OPTICS DBSCAN extraction')
  call require(model%n_features_in_==1.and.model%min_samples_==2,'CSR OPTICS metadata')
  call require(all(model%ordering_==[1,2,3,4,5,6,7]),'CSR OPTICS ordered components')
  call require(.not.ieee_is_finite(model%core_distances_(7)),'CSR OPTICS unreachable noise')
  graph=compute_optics_graph(x,2,1._dp,'euclidean')
  fraction=compute_optics_graph(x,0._dp,1._dp,'euclidean')
  call require(all(graph%ordering==model%ordering_).and.all(fraction%ordering==graph%ordering),'CSR functional graphs')
  call require(all(graph%predecessor==model%predecessor_),'CSR functional predecessor state')
  fraction=compute_optics_graph(a,0._dp,1._dp,'euclidean')
  call require(all(fraction%ordering==graph%ordering),'dense zero-fraction graph matches CSR')
  copy=model;model%cluster_method='xi';call model%fit(x)
  call require(all(copy%labels_==labels),'CSR OPTICS copies own fitted graph arrays')
  call require(all(x%data==saved%data).and.all(x%indices==saved%indices).and. &
    all(x%indptr==saved%indptr),'CSR OPTICS preserves caller storage')
  model%metric='minkowski';model%cluster_method='dbscan';model%max_eps=0;model%eps=0
  call model%fit(x)
  call require(all(model%labels_==-1),'CSR Minkowski accepts an all-unreachable graph')
  print *,'CSR OPTICS reachability, extraction, functional fractions and caller storage passed'
contains
  subroutine memory_case()
    integer,parameter::n=2000,p=1000000
    type(optics)::large
    type(csr_matrix)::features
    integer::i
    features%n_rows=n;features%n_cols=p;features%indptr=[(i,i=1,n+1)]
    features%indices=[(i,i=1,n)];features%data=spread(1._dp,1,n)
    large%min_samples=2;large%metric='euclidean';large%max_eps=0
    call large%fit(features)
    call require(large%n_features_in_==p.and.all(large%labels_==-1),'large sparse OPTICS all-unreachable graph')
    call require(all(.not.ieee_is_finite(large%core_distances_)),'large sparse OPTICS core threshold')
    print *,'2000 x 1000000 CSR OPTICS passed without dense training storage'
  end subroutine
end program
