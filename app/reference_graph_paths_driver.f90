program reference_graph_paths_driver
  use sklearn_common,only:dp,require
  use sklearn_graph,only:single_source_shortest_path_length
  use sklearn_sparse,only:csr_matrix
  implicit none
  type(csr_matrix)::graph
  real(dp),allocatable::dense(:,:)
  integer,allocatable::integers(:,:),lengths(:)
  integer::n,p,mode,source,limit,i,nnz,u,v
  integer,allocatable::cutoff
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)n,p,mode,source,limit
  if(limit/=-1)cutoff=limit
  if(mode==3)then
    read(u,*)nnz;graph%n_rows=n;graph%n_cols=p
    allocate(graph%indptr(n+1),graph%indices(nnz),graph%data(nnz))
    read(u,*)graph%indptr
    if(nnz>0)then
      read(u,*)graph%indices;read(u,*)graph%data
    end if
    lengths=single_source_shortest_path_length(graph,source,cutoff)
  else if(mode==0)then
    allocate(dense(n,p))
    do i=1,n
      if(p>0)read(u,*)dense(i,:)
    end do
    lengths=single_source_shortest_path_length(dense,source,cutoff)
  else
    allocate(integers(n,p))
    do i=1,n
      if(p>0)read(u,*)integers(i,:)
    end do
    if(mode==1)then
      lengths=single_source_shortest_path_length(integers,source,cutoff)
    else
      call require(mode==2,'unknown graph reference input mode')
      lengths=single_source_shortest_path_length(integers/=0,source,cutoff)
    end if
  end if
  write(v,*)size(lengths);write(v,*)lengths
end program
