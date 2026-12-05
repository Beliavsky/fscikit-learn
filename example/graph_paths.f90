program graph_paths_example
  use sklearn,only:dp,csr_matrix,csr_from_dense,single_source_shortest_path_length
  implicit none
  type(csr_matrix)::sparse
  real(dp)::graph(5,5)
  integer,allocatable::lengths(:)
  graph=0;graph(1,2)=1;graph(2,3)=1;graph(3,4)=1
  lengths=single_source_shortest_path_length(graph,1)
  if(any(lengths/=[0,1,2,3,-1]))error stop 'incorrect public dense graph paths'
  print *,'Graph shortest paths:',lengths
  sparse=csr_from_dense(graph);sparse%data=0
  lengths=single_source_shortest_path_length(sparse,1,1)
  if(any(lengths/=[0,1,-1,-1,-1]))error stop 'incorrect public sparse graph cutoff'
  print *,'Graph CSR cutoff:',lengths
end program
