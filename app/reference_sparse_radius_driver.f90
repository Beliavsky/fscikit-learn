program reference_sparse_radius_driver
  use sklearn_common,only:dp,require
  use sklearn_neighbors,only:radius_neighbors_regressor,radius_neighbors_classifier,neighbor_probability,radius_neighbors_graph
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf
  implicit none
  type(radius_neighbors_regressor)::reg
  type(radius_neighbors_classifier)::clf
  type(csr_matrix)::sx,sq,empty,saved_x,saved_q,graph
  type(neighbor_probability),allocatable::prob(:)
  real(dp),allocatable::x(:,:),query(:,:),ry(:,:),truth(:,:),prediction(:,:),sw(:)
  integer,allocatable::cy(:,:),ct(:,:),labels(:,:)
  integer::n,p,m,t,mode,matrix_target,training_kind,query_kind,metric,weights,score,mutate,outlier,i,j,unit,out
  character(16)::name,weight_name
  real(dp)::power,radius
  character(1024)::input_path,output_path
  call get_command_argument(1,input_path);call get_command_argument(2,output_path)
  open(newunit=unit,file=trim(input_path),status='old')
  read(unit,*)n,p,m,t,mode,matrix_target,training_kind,query_kind,metric,weights,score,mutate,outlier
  read(unit,*)radius
  allocate(x(n,p),query(m,p),sw(m));read(unit,*)sw
  do i=1,n
    read(unit,*)x(i,:)
  end do
  do i=1,m
    read(unit,*)query(i,:)
  end do
  if(mode==0)then
    allocate(ry(n,t),truth(m,t))
    do i=1,n
      read(unit,*)ry(i,:)
    end do
    do i=1,m
      read(unit,*)truth(i,:)
    end do
  else
    allocate(cy(n,t),ct(m,t))
    do i=1,n
      read(unit,*)cy(i,:)
    end do
    do i=1,m
      read(unit,*)ct(i,:)
    end do
  end if
  close(unit)
  name='euclidean';power=2
  select case(metric)
  case(1)
    name='manhattan'
  case(2)
    name='cosine'
  case(3)
    name='precomputed'
  case(4:8)
    name='minkowski'
    select case(metric)
    case(4)
      power=1
    case(5)
      power=2
    case(6)
      power=3
    case(7)
      power=ieee_value(0._dp,ieee_positive_inf)
    case(8)
      power=.5_dp
    end select
  case(9)
    name='l2'
  case(10)
    name='l1'
  case(11)
    name='cityblock'
  end select
  weight_name='uniform';if(weights==1)weight_name='distance'
  reg%radius=radius;reg%weights=weight_name;reg%metric=name;reg%p=power
  clf%radius=radius;clf%weights=weight_name;clf%metric=name;clf%p=power
  clf%outlier_mode='error'
  if(outlier==1)clf%outlier_mode='most_frequent'
  if(outlier==2)then
    clf%outlier_mode='label';clf%outlier_label=-99
    if(t>1)clf%outlier_labels=[-99,99]
  end if
  if(training_kind>0)then
    sx=make_sparse(x,training_kind);saved_x=sx
    if(mode==0)then
      if(matrix_target==1)then
        call reg%fit(sx,ry)
      else
        call reg%fit(sx,ry(:,1))
      end if
    else
      if(matrix_target==1)then
        call clf%fit(sx,cy)
      else
        call clf%fit(sx,cy(:,1))
      end if
    end if
  else
    if(mode==0)then
      if(matrix_target==1)then
        call reg%fit(x,ry)
      else
        call reg%fit(x,ry(:,1))
      end if
    else
      if(matrix_target==1)then
        call clf%fit(x,cy)
      else
        call clf%fit(x,cy(:,1))
      end if
    end if
  end if
  if(query_kind>=2)then
    sq=make_sparse(query,query_kind-1);saved_q=sq
  end if
  if(mutate==1)then
    empty=csr_from_arrays(1,p,[1,1],[integer::],[real(dp)::])
    if(mode==0)then
      prediction=reg%predict_matrix(empty)
    else
      labels=clf%predict_matrix(empty)
    end if
  end if
  open(newunit=out,file=trim(output_path),status='replace')
  if(mode==0)then
    write(out,*)reg%n_features_in_,reg%n_samples_fit_,reg%n_outputs_,merge(1,0,reg%matrix_target_)
    select case(query_kind)
    case(0)
      prediction=reg%predict_matrix()
    case(1)
      prediction=reg%predict_matrix(query)
    case default
      prediction=reg%predict_matrix(sq)
    end select
    call matrix(prediction)
    if(score==1)then
      select case(query_kind)
      case(0)
        write(out,*)reg%score(y=truth,sample_weight=sw)
      case(1)
        write(out,*)reg%score(query,truth,sw)
      case default
        write(out,*)reg%score(sq,truth,sw)
      end select
    end if
  else
    write(out,*)clf%n_features_in_,clf%n_samples_fit_,clf%n_outputs_,merge(1,0,clf%outputs_2d_)
    select case(query_kind)
    case(0)
      labels=clf%predict_matrix();prob=clf%predict_proba_multioutput()
    case(1)
      labels=clf%predict_matrix(query);prob=clf%predict_proba_multioutput(query)
    case default
      labels=clf%predict_matrix(sq);prob=clf%predict_proba_multioutput(sq)
    end select
    do i=1,size(labels,1)
      write(out,*)labels(i,:)
    end do
    do j=1,size(prob)
      write(out,*)size(prob(j)%classes);write(out,*)prob(j)%classes
      call matrix(prob(j)%values)
    end do
    if(score==1)then
      select case(query_kind)
      case(0)
        write(out,*)clf%score(y=ct,sample_weight=sw)
      case(1)
        write(out,*)clf%score(query,ct,sw)
      case default
        write(out,*)clf%score(sq,ct,sw)
      end select
    end if
  end if
  do i=0,1
    if(mode==0)then
      graph=radius_neighbors_graph(reg,radius,mode='distance',metric=name,p=power,include_self=i==1)
    else
      graph=radius_neighbors_graph(clf,radius,mode='distance',metric=name,p=power,include_self=i==1)
    end if
    write(out,*)graph%n_rows,graph%n_cols,size(graph%data)
    write(out,*)graph%indptr-1
    write(out,*)graph%indices-1
    write(out,'(*(es25.16e3,1x))')graph%data
  end do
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
