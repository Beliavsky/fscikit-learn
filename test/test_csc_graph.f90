program test_csc_graph
  use sklearn_common,only:dp,require
  use sklearn_csc,only:csc_matrix,csc_from_arrays
  use sklearn_graph,only:single_source_shortest_path_length
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  use,intrinsic::ieee_exceptions
  implicit none
  type(csc_matrix)::graph,original
  integer,allocatable::lengths(:)
  integer::i
  type(ieee_status_type)::status
  logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
  graph=csc_from_arrays(5,5,[1,2,5,6,7,7],[3,1,1,1,2,3,5], &
    [0._dp,0._dp,1._dp,-1._dp,ieee_value(0._dp,ieee_quiet_nan),ieee_value(0._dp,ieee_positive_inf),99._dp])
  original=graph
  lengths=single_source_shortest_path_length(graph,1)
  call require(all(lengths==[0,1,2,3,-1]),'CSC structural zero, cancellation, NaN and Inf edges')
  call require(all(single_source_shortest_path_length(graph,1,0)==[0,-1,-1,-1,-1]),'CSC zero cutoff')
  call require(all(single_source_shortest_path_length(graph,1,1)==[0,1,-1,-1,-1]),'CSC depth cutoff')
  call require(all(single_source_shortest_path_length(graph,5)==[-1,-1,-1,-1,0]),'CSC disconnected vertex')
  call require(all(graph%indptr==original%indptr).and.all(graph%indices==original%indices).and. &
    all(transfer(graph%data,[0_int64])==transfer(original%data,[0_int64])),'CSC graph raw input and tail remain unchanged')
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.)
  call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  lengths=single_source_shortest_path_length(graph,1)
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC graph preserves caller IEEE modes and flags')
  call ieee_set_status(status)
  ! The CSC chain stores incoming edges by column. Its numeric data are all
  ! zero, and the unused trailing edge must not close the chain into a cycle.
  graph%n_rows=100000;graph%n_cols=100000
  deallocate(graph%indptr,graph%indices,graph%data)
  allocate(graph%indptr(100001),graph%indices(100000),graph%data(100000))
  graph%indptr=[(i,i=1,100000),100000];graph%indices=[(i,i=2,100000),1];graph%data=0
  lengths=single_source_shortest_path_length(graph,100000)
  call require(all(lengths==[(100000-i,i=1,100000)]),'large zero-valued CSC chain remains sparse')
  lengths=single_source_shortest_path_length(graph,1)
  call require(lengths(1)==0.and.all(lengths(2:)==-1),'inactive CSC edge is not traversed')
  print *,'CSC graph BFS structural edges, nonmutation, IEEE and large sparse chain: PASS'
end program
