program test_graph_paths
  use sklearn_common,only:dp,require
  use sklearn_graph,only:single_source_shortest_path_length
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(csr_matrix)::graph
  integer::adjacency(5,5),i
  integer,allocatable::lengths(:)
  real(dp)::real_graph(5,5)
  adjacency=0;adjacency(1,2)=1;adjacency(2,3)=1;adjacency(3,1)=1;adjacency(3,4)=1
  lengths=single_source_shortest_path_length(adjacency,1)
  call require(all(lengths==[0,1,2,3,-1]),'directed cyclic graph and unreachable vertex')
  call require(all(single_source_shortest_path_length(adjacency/=0,1,1)==[0,1,-1,-1,-1]),'logical adjacency cutoff')
  call require(all(single_source_shortest_path_length(adjacency,1,0)==[0,-1,-1,-1,-1]),'zero cutoff retains source')
  real_graph=real(adjacency,dp)
  real_graph(1,2)=ieee_value(0._dp,ieee_quiet_nan);real_graph(2,3)=ieee_value(0._dp,ieee_positive_inf)
  call require(all(single_source_shortest_path_length(real_graph,1)==lengths),'nonfinite dense entries are edges')
  graph=csr_from_arrays(5,5,[1,4,5,7,7,7],[2,2,2,3,1,4],[0._dp,1._dp,-1._dp,0._dp,0._dp,0._dp])
  call require(all(single_source_shortest_path_length(graph,1)==lengths),'stored zeros and cancelled duplicates remain edges')
  call require(size(graph%data)==6.and.all(graph%indices==[2,2,2,3,1,4]),'CSR input remains owned and unmodified')
  ! A sparse chain large enough that an accidental dense design is prohibitive.
  graph%n_rows=100000;graph%n_cols=100000
  deallocate(graph%indptr,graph%indices,graph%data)
  allocate(graph%indptr(100001),graph%indices(99999),graph%data(99999))
  graph%indptr=[(i,i=1,100000),100000];graph%indices=[(i,i=2,100000)];graph%data=0
  lengths=single_source_shortest_path_length(graph,1)
  call require(all(lengths==[(i,i=0,99999)]),'large sparse chain streams stored edges')
  print *,'Graph BFS dense/CSR, cutoffs, structural zeros and large-chain checks: PASS'
end program
