program reference_sparse_neighbor_transformers_driver
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
  implicit none
  type(kneighbors_transformer)::kn
  type(radius_neighbors_transformer)::rn
  type(csr_matrix)::sx,sq,empty,graph,saved_x,saved_q
  real(dp),allocatable::x(:,:),query(:,:)
  character(48),allocatable::names(:)
  integer::n,p,m,k,family,mode,training_kind,query_kind,metric,mutate,i,unit,out
  real(dp)::radius,power
  character(16)::metric_name,mode_name
  character(1024)::input_path,output_path
  call get_command_argument(1,input_path);call get_command_argument(2,output_path)
  open(newunit=unit,file=trim(input_path),status='old')
  read(unit,*)n,p,m,k,family,mode,training_kind,query_kind,metric,mutate
  read(unit,*)radius
  allocate(x(n,p),query(m,p))
  do i=1,n
    read(unit,*)x(i,:)
  end do
  do i=1,m
    read(unit,*)query(i,:)
  end do
  close(unit)
  metric_name='euclidean';power=2
  select case(metric)
  case(1)
    metric_name='manhattan'
  case(2)
    metric_name='cosine'
  case(3)
    metric_name='precomputed'
  case(4:6)
    metric_name='minkowski';power=metric-3
  case(7)
    metric_name='l2'
  case(8)
    metric_name='l1'
  case(9)
    metric_name='cityblock'
  end select
  mode_name='distance';if(mode==1)mode_name='connectivity'
  kn%metric=metric_name;kn%p=power;kn%mode=mode_name;kn%n_neighbors=k
  rn%metric=metric_name;rn%p=power;rn%mode=mode_name;rn%radius=radius
  if(training_kind>0)then
    sx=make_sparse(x,training_kind);saved_x=sx
  end if
  if(query_kind>=2.and.query_kind<=4)then
    sq=make_sparse(query,query_kind-1);saved_q=sq
  end if
  if(family==0)then
    if(training_kind==0)then
      call kn%fit(x)
    else
      call kn%fit(sx)
    end if
    if(mutate==1)then
      empty=csr_from_arrays(1,p,[1,1],[integer::],[real(dp)::]);graph=kn%transform(empty)
    end if
    select case(query_kind)
    case(0)
      graph=kn%transform()
    case(1)
      graph=kn%transform(query)
    case(2:4)
      graph=kn%transform(sq)
    case(5)
      if(training_kind==0)then
        graph=kn%fit_transform(x)
      else
        graph=kn%fit_transform(sx)
      end if
    case(6)
      if(training_kind==0)then
        graph=kn%transform(x,self_query=.true.)
      else
        graph=kn%transform(sx,self_query=.true.)
      end if
    end select
    names=kn%get_feature_names_out()
    open(newunit=out,file=trim(output_path),status='replace')
    write(out,*)kn%n_features_in_,kn%n_features_out_,kn%n_samples_fit_
  else
    if(training_kind==0)then
      call rn%fit(x)
    else
      call rn%fit(sx)
    end if
    if(mutate==1)then
      empty=csr_from_arrays(1,p,[1,1],[integer::],[real(dp)::]);graph=rn%transform(empty)
    end if
    select case(query_kind)
    case(0)
      graph=rn%transform()
    case(1)
      graph=rn%transform(query)
    case(2:4)
      graph=rn%transform(sq)
    case(5)
      if(training_kind==0)then
        graph=rn%fit_transform(x)
      else
        graph=rn%fit_transform(sx)
      end if
    case(6)
      if(training_kind==0)then
        graph=rn%transform(x,self_query=.true.)
      else
        graph=rn%transform(sx,self_query=.true.)
      end if
    end select
    names=rn%get_feature_names_out()
    open(newunit=out,file=trim(output_path),status='replace')
    write(out,*)rn%n_features_in_,rn%n_features_out_,rn%n_samples_fit_
  end if
  do i=1,size(names)
    write(out,'(a)')trim(names(i))
  end do
  write(out,*)graph%n_rows,graph%n_cols,size(graph%data)
  write(out,*)graph%indptr-1;write(out,*)graph%indices-1
  write(out,'(*(es25.16e3,1x))')graph%data
  if(training_kind>0)call unchanged(sx,saved_x)
  if(query_kind>=2.and.query_kind<=4)call unchanged(sq,saved_q)
  close(out)
contains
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
