program reference_csc_graph_driver
  use sklearn_common,only:dp
  use sklearn_csc,only:csc_matrix
  use sklearn_graph,only:single_source_shortest_path_length
  implicit none
  type(csc_matrix)::graph
  integer,allocatable::lengths(:),cutoff
  integer::u,v,slots,source,limit
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)graph%n_rows,graph%n_cols,slots,source,limit
  if(limit/=-1)cutoff=limit
  allocate(graph%indptr(graph%n_cols+1),graph%indices(slots),graph%data(slots))
  read(u,*)graph%indptr
  if(slots>0)then
    read(u,*)graph%indices;read(u,*)graph%data
  end if
  lengths=single_source_shortest_path_length(graph,source,cutoff)
  write(v,*)size(lengths);write(v,*)lengths
  write(v,*)size(graph%data),graph%nnz()
  write(v,*)graph%indptr;write(v,*)graph%indices
  write(v,'(*(es26.17e3,1x))')graph%data
end program
