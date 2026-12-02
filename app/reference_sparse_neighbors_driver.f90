program reference_sparse_neighbors_driver
  use sklearn_common,only:dp,require
  use sklearn_neighbors,only:nearest_neighbors
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf
  implicit none
  type(nearest_neighbors)::model
  type(csr_matrix)::sx,sq,empty,graph,saved_x,saved_q
  real(dp),allocatable::x(:,:),query(:,:),distances(:,:)
  integer,allocatable::indices(:,:)
  integer::n,p,m,k,training_kind,query_kind,metric,algorithm,sorted,mutate,i,unit,out
  real(dp)::radius
  character(1024)::input_path,output_path
  call get_command_argument(1,input_path);call get_command_argument(2,output_path)
  open(newunit=unit,file=trim(input_path),status='old')
  read(unit,*)n,p,m,k,training_kind,query_kind,metric,algorithm,radius,sorted,mutate
  allocate(x(n,p),query(m,p))
  do i=1,n
    read(unit,*)x(i,:)
  end do
  do i=1,m
    read(unit,*)query(i,:)
  end do
  close(unit)
  model%n_neighbors=k;model%radius=radius
  select case(metric)
  case(0)
    model%metric='euclidean'
  case(1)
    model%metric='manhattan'
  case(2)
    model%metric='cosine'
  case(3)
    model%metric='precomputed'
  case(4:7)
    model%metric='minkowski'
    select case(metric)
    case(4)
      model%p=1
    case(5)
      model%p=2
    case(6)
      model%p=3
    case(7)
      model%p=ieee_value(0._dp,ieee_positive_inf)
    end select
  end select
  select case(algorithm)
  case(0)
    model%algorithm='auto'
  case(1)
    model%algorithm='brute'
  case(2)
    model%algorithm='kd_tree'
  case(3)
    model%algorithm='ball_tree'
  end select
  if(training_kind==0)then
    call model%fit(x)
  else
    sx=make_sparse(x,training_kind);saved_x=sx;call model%fit(sx)
  end if
  if(mutate==1)then
    empty=csr_from_arrays(1,p,[1,1],[integer::],[real(dp)::])
    call model%kneighbors(empty,distances,indices)
  end if
  if(query_kind>=2)then
    sq=make_sparse(query,query_kind-1);saved_q=sq
  end if
  open(newunit=out,file=trim(output_path),status='replace')
  write(out,*)model%n_features_in_,model%n_samples_fit_
  write(out,'(a)')trim(model%fit_method_)
  select case(query_kind)
  case(0)
    call model%kneighbors(distances=distances,indices=indices)
  case(1)
    call model%kneighbors(query,distances,indices)
  case default
    call model%kneighbors(sq,distances,indices)
  end select
  call matrix(distances)
  do i=1,size(indices,1)
    write(out,*)indices(i,:)
  end do
  select case(query_kind)
  case(0)
    graph=model%kneighbors_graph_csr(mode='distance')
  case(1)
    graph=model%kneighbors_graph_csr(query,mode='distance')
  case default
    graph=model%kneighbors_graph_csr(sq,mode='distance')
  end select
  call write_graph(graph)
  select case(query_kind)
  case(0)
    graph=model%radius_neighbors_graph(radius=radius,mode='distance',sort_results=sorted==1)
  case(1)
    graph=model%radius_neighbors_graph(query,radius=radius,mode='distance',sort_results=sorted==1)
  case default
    graph=model%radius_neighbors_graph(sq,radius=radius,mode='distance',sort_results=sorted==1)
  end select
  call write_graph(graph)
  if(training_kind>0)call unchanged(sx,saved_x)
  if(query_kind>=2)call unchanged(sq,saved_q)
  close(out)
contains
  subroutine matrix(a)
    real(dp),intent(in)::a(:,:)
    integer::row
    do row=1,size(a,1)
      write(out,'(*(es25.16e3,1x))')a(row,:)
    end do
  end subroutine
  subroutine write_graph(a)
    type(csr_matrix),intent(in)::a
    write(out,*)a%n_rows,a%n_cols,size(a%data)
    write(out,*)a%indptr;write(out,*)a%indices
    write(out,'(*(es25.16e3,1x))')a%data
  end subroutine
  function make_sparse(a,kind)result(value)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::kind
    type(csr_matrix)::value
    integer::row,col,pos,ptr(size(a,1)+1),idx(size(a,1)*(2*size(a,2)+1))
    real(dp)::data(size(idx))
    if(kind/=2)then
      value=csr_from_dense(a,store_zeros=kind==3);return
    end if
    pos=1
    do row=1,size(a,1)
      ptr(row)=pos
      do col=size(a,2),1,-1
        idx(pos:pos+1)=col;data(pos:pos+1)=[.25_dp*a(row,col),.75_dp*a(row,col)];pos=pos+2
      end do
      idx(pos)=1;data(pos)=0;pos=pos+1
    end do
    ptr(size(a,1)+1)=pos
    value=csr_from_arrays(size(a,1),size(a,2),ptr,idx,data)
  end function
  subroutine unchanged(a,b)
    type(csr_matrix),intent(in)::a,b
    call require(all(a%data==b%data).and.all(a%indices==b%indices).and.all(a%indptr==b%indptr), &
      'sparse neighbor caller arrays changed')
  end subroutine
end program
