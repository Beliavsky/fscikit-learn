program csc_graph
  use sklearn,only:dp,csc_matrix,csc_from_arrays,single_source_shortest_path_length
  implicit none
  type(csc_matrix)::graph
  integer,allocatable::lengths(:)
  graph=csc_from_arrays(5,5,[1,2,4,5,6,6],[3,1,1,2,3],[0._dp,1._dp,-1._dp,0._dp,0._dp])
  lengths=single_source_shortest_path_length(graph,1)
  if(any(lengths/=[0,1,2,3,-1]))error stop 'CSC graph paths'
  print *,'CSC graph paths:',lengths
  lengths=single_source_shortest_path_length(graph,1,cutoff=1)
  if(any(lengths/=[0,1,-1,-1,-1]))error stop 'CSC graph cutoff'
  print *,'CSC graph cutoff:',lengths
end program
