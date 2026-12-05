! sklearn 1.6.1 utils/graph.py single_source_shortest_path_length (BSD).
! Source credits NetworkX. Retained notices apply; typed queue/storage adapters
! and the one-based vector result are original MIT integration.
module sklearn_graph
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  implicit none
  private
  public::single_source_shortest_path_length
  interface single_source_shortest_path_length
    module procedure shortest_real,shortest_integer,shortest_logical,shortest_csr
    module procedure shortest_csc
  end interface
contains
  function shortest_csc(graph,source,cutoff) result(lengths)
    type(csc_matrix),intent(in)::graph
    integer,intent(in)::source
    integer,optional,intent(in)::cutoff
    integer,allocatable::lengths(:)
    type(csr_matrix)::rows
    ! Source CSC -> LIL traverses a CSR conversion. Preserve every active
    ! stored edge, including explicit zeros and duplicate cancellations.
    ! The owned conversion copies storage and ignores inactive capacity.
    rows=csr_from_csc(graph)
    lengths=shortest_csr(rows,source,cutoff)
  end function

  function shortest_real(graph,source,cutoff) result(lengths)
    real(dp),intent(in)::graph(:,:)
    integer,intent(in)::source
    integer,optional,intent(in)::cutoff
    integer,allocatable::lengths(:)
    lengths=shortest_paths(size(graph,1),size(graph,2),source,cutoff,real_graph=graph)
  end function

  function shortest_integer(graph,source,cutoff) result(lengths)
    integer,intent(in)::graph(:,:)
    integer,intent(in)::source
    integer,optional,intent(in)::cutoff
    integer,allocatable::lengths(:)
    lengths=shortest_paths(size(graph,1),size(graph,2),source,cutoff,integer_graph=graph)
  end function

  function shortest_logical(graph,source,cutoff) result(lengths)
    logical,intent(in)::graph(:,:)
    integer,intent(in)::source
    integer,optional,intent(in)::cutoff
    integer,allocatable::lengths(:)
    lengths=shortest_paths(size(graph,1),size(graph,2),source,cutoff,logical_graph=graph)
  end function

  function shortest_csr(graph,source,cutoff) result(lengths)
    type(csr_matrix),intent(in)::graph
    integer,intent(in)::source
    integer,optional,intent(in)::cutoff
    integer,allocatable::lengths(:)
    call graph%validate()
    lengths=shortest_paths(graph%n_rows,graph%n_cols,source,cutoff,sparse_graph=graph)
  end function

  function shortest_paths(nrows,ncols,source,cutoff,real_graph,integer_graph,logical_graph,sparse_graph) result(lengths)
    integer,intent(in)::nrows,ncols,source
    integer,optional,intent(in)::cutoff
    real(dp),optional,intent(in)::real_graph(:,:)
    integer,optional,intent(in)::integer_graph(:,:)
    logical,optional,intent(in)::logical_graph(:,:)
    type(csr_matrix),optional,intent(in)::sparse_graph
    integer,allocatable::lengths(:),queue(:)
    integer::head,tail,vertex,column,entry,limit,depth
    logical::edge
    call require(nrows<huge(1),'shortest path row count exceeds integer capacity')
    call require(source>=1.and.source<=nrows,'shortest path source is outside graph rows')
    limit=huge(1)
    if(present(cutoff))then
      call require(cutoff>=0,'shortest path cutoff must be nonnegative')
      limit=cutoff
    end if
    allocate(lengths(nrows),queue(nrows));lengths=-1
    lengths(source)=0;head=1;tail=1;queue(1)=source
    do while(head<=tail)
      vertex=queue(head);head=head+1
      if(lengths(vertex)>=limit)cycle
      depth=lengths(vertex)+1
      if(present(sparse_graph))then
        ! scipy CSR -> LIL retains explicitly stored zeros (and duplicate
        ! cancellations). Every stored column therefore represents an edge.
        do entry=sparse_graph%indptr(vertex),sparse_graph%indptr(vertex+1)-1
          column=sparse_graph%indices(entry)
          call visit(column)
        end do
      else
        do column=1,ncols
          if(present(real_graph))then
            edge=ieee_is_nan(real_graph(vertex,column))
            if(.not.edge)edge=real_graph(vertex,column)/=0
          else if(present(integer_graph))then
            edge=integer_graph(vertex,column)/=0
          else
            edge=logical_graph(vertex,column)
          end if
          if(edge)call visit(column)
        end do
      end if
    end do
  contains
    subroutine visit(node)
      integer,intent(in)::node
      ! Rectangular inputs are allowed, as in Source. A reachable column with
      ! no corresponding row fails when its level is within the cutoff.
      call require(node<=nrows,'shortest path reaches a node outside graph rows')
      if(lengths(node)>=0)return
      tail=tail+1;queue(tail)=node;lengths(node)=depth
    end subroutine
  end function
end module
