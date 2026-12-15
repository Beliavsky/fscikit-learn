program reference_supervised_neighbor_queries
  use sklearn_common,only:dp
  use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier, &
    radius_neighbors_regressor,radius_neighbor_row
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(kneighbors_classifier)::kc,kc_empty
  type(kneighbors_regressor)::kr,kr_empty
  type(radius_neighbors_classifier)::rc,rc_empty
  type(radius_neighbors_regressor)::rr,rr_empty
  type(radius_neighbor_row),allocatable::rows(:)
  type(csr_matrix)::sx,sq,g
  real(dp),allocatable::x(:,:),q(:,:),target(:,:),d(:,:),dense(:,:)
  integer,allocatable::labels(:,:),ids(:,:)
  integer::model,family,n,p,m,storage,query_storage,implicit_query,fit_k,query_k,sorted,mutate,outputs,status,i,j,nnz,at
  real(dp)::fit_radius,query_radius,power
  character(16)::metric,mode
  do
    read(*,*,iostat=status)model,family,n,p,m,storage,query_storage,implicit_query,fit_k,query_k, &
      fit_radius,query_radius,metric,power,sorted,mode,mutate,outputs
    if(status/=0)exit
    allocate(x(n,p),q(m,p),target(n,outputs),labels(n,outputs))
    do i=1,n;read(*,*)x(i,:);end do
    do i=1,m;read(*,*)q(i,:);end do
    do j=1,outputs
      do i=1,n;target(i,j)=real(2*i+j,dp)/7;labels(i,j)=mod(i,3)+3*j;end do
    end do
    sx=csr_from_dense(x,store_zeros=metric=='precomputed');sq=csr_from_dense(q,store_zeros=metric=='precomputed')
    kc=kc_empty;kr=kr_empty;rc=rc_empty;rr=rr_empty
    kc%algorithm='brute';kr%algorithm='brute';rc%algorithm='brute';rr%algorithm='brute'
    select case(model)
    case(0)
      kc%metric=metric;kc%p=power
      kc%n_neighbors=fit_k
      if(storage==0)then
        if(outputs==1)then
          call kc%fit(x,labels(:,1))
        else
          call kc%fit(x,labels)
        end if
      else
        if(outputs==1)then
          call kc%fit(sx,labels(:,1))
        else
          call kc%fit(sx,labels)
        end if
      end if
      if(mutate/=0)then
        kc%metric='invalid';kc%p=-1;kc%weights='invalid'
        kc%n_neighbors=min(3,n-1)
      end if
      select case(family)
      case(0)
        if(implicit_query/=0)then
          if(query_k<0)then
            call kc%kneighbors(distances=d,indices=ids)
          else
            call kc%kneighbors(distances=d,indices=ids,n_neighbors=query_k)
          end if
        else if(query_storage==0)then
          if(query_k<0)then
            call kc%kneighbors(q,distances=d,indices=ids)
          else
            call kc%kneighbors(q,distances=d,indices=ids,n_neighbors=query_k)
          end if
        else
          if(query_k<0)then
            call kc%kneighbors(sq,distances=d,indices=ids)
          else
            call kc%kneighbors(sq,distances=d,indices=ids,n_neighbors=query_k)
          end if
        end if
      case(1)
        if(implicit_query/=0)then
          if(query_k<0)then
            g=kc%kneighbors_graph_csr(mode=mode)
          else
            g=kc%kneighbors_graph_csr(mode=mode,n_neighbors=query_k)
          end if
        else if(query_storage==0)then
          if(query_k<0)then
            g=kc%kneighbors_graph_csr(q,mode=mode)
          else
            g=kc%kneighbors_graph_csr(q,mode=mode,n_neighbors=query_k)
          end if
        else
          if(query_k<0)then
            g=kc%kneighbors_graph_csr(sq,mode=mode)
          else
            g=kc%kneighbors_graph_csr(sq,mode=mode,n_neighbors=query_k)
          end if
        end if
      case(2)
        if(implicit_query/=0)then
          if(query_k<0)then
            dense=kc%kneighbors_graph(mode=mode)
          else
            dense=kc%kneighbors_graph(mode=mode,n_neighbors=query_k)
          end if
        else if(query_storage==0)then
          if(query_k<0)then
            dense=kc%kneighbors_graph(q,mode=mode)
          else
            dense=kc%kneighbors_graph(q,mode=mode,n_neighbors=query_k)
          end if
        else
          if(query_k<0)then
            dense=kc%kneighbors_graph(sq,mode=mode)
          else
            dense=kc%kneighbors_graph(sq,mode=mode,n_neighbors=query_k)
          end if
        end if
      end select
    case(1)
      kr%metric=metric;kr%p=power
      kr%n_neighbors=fit_k
      if(storage==0)then
        if(outputs==1)then
          call kr%fit(x,target(:,1))
        else
          call kr%fit(x,target)
        end if
      else
        if(outputs==1)then
          call kr%fit(sx,target(:,1))
        else
          call kr%fit(sx,target)
        end if
      end if
      if(mutate/=0)then
        kr%metric='invalid';kr%p=-1;kr%weights='invalid'
        kr%n_neighbors=min(3,n-1)
      end if
      select case(family)
      case(0)
        if(implicit_query/=0)then
          if(query_k<0)then
            call kr%kneighbors(distances=d,indices=ids)
          else
            call kr%kneighbors(distances=d,indices=ids,n_neighbors=query_k)
          end if
        else if(query_storage==0)then
          if(query_k<0)then
            call kr%kneighbors(q,distances=d,indices=ids)
          else
            call kr%kneighbors(q,distances=d,indices=ids,n_neighbors=query_k)
          end if
        else
          if(query_k<0)then
            call kr%kneighbors(sq,distances=d,indices=ids)
          else
            call kr%kneighbors(sq,distances=d,indices=ids,n_neighbors=query_k)
          end if
        end if
      case(1)
        if(implicit_query/=0)then
          if(query_k<0)then
            g=kr%kneighbors_graph_csr(mode=mode)
          else
            g=kr%kneighbors_graph_csr(mode=mode,n_neighbors=query_k)
          end if
        else if(query_storage==0)then
          if(query_k<0)then
            g=kr%kneighbors_graph_csr(q,mode=mode)
          else
            g=kr%kneighbors_graph_csr(q,mode=mode,n_neighbors=query_k)
          end if
        else
          if(query_k<0)then
            g=kr%kneighbors_graph_csr(sq,mode=mode)
          else
            g=kr%kneighbors_graph_csr(sq,mode=mode,n_neighbors=query_k)
          end if
        end if
      case(2)
        if(implicit_query/=0)then
          if(query_k<0)then
            dense=kr%kneighbors_graph(mode=mode)
          else
            dense=kr%kneighbors_graph(mode=mode,n_neighbors=query_k)
          end if
        else if(query_storage==0)then
          if(query_k<0)then
            dense=kr%kneighbors_graph(q,mode=mode)
          else
            dense=kr%kneighbors_graph(q,mode=mode,n_neighbors=query_k)
          end if
        else
          if(query_k<0)then
            dense=kr%kneighbors_graph(sq,mode=mode)
          else
            dense=kr%kneighbors_graph(sq,mode=mode,n_neighbors=query_k)
          end if
        end if
      end select
    case(2)
      rc%metric=metric;rc%p=power
      rc%radius=fit_radius
      if(storage==0)then
        if(outputs==1)then
          call rc%fit(x,labels(:,1))
        else
          call rc%fit(x,labels)
        end if
      else
        if(outputs==1)then
          call rc%fit(sx,labels(:,1))
        else
          call rc%fit(sx,labels)
        end if
      end if
      if(mutate/=0)then
        rc%metric='invalid';rc%p=-1;rc%weights='invalid'
        rc%radius=query_radius
      end if
      if(implicit_query/=0)then
        if(query_k<0)then
          if(family==3)then
            rows=rc%radius_neighbors(sort_results=sorted/=0)
          else
            g=rc%radius_neighbors_graph(mode=mode,sort_results=sorted/=0)
          end if
        else
          if(family==3)then
            rows=rc%radius_neighbors(sort_results=sorted/=0,radius=query_radius)
          else
            g=rc%radius_neighbors_graph(mode=mode,sort_results=sorted/=0,radius=query_radius)
          end if
        end if
      else if(query_storage==0)then
        if(query_k<0)then
          if(family==3)then
            rows=rc%radius_neighbors(q,sort_results=sorted/=0)
          else
            g=rc%radius_neighbors_graph(q,mode=mode,sort_results=sorted/=0)
          end if
        else
          if(family==3)then
            rows=rc%radius_neighbors(q,sort_results=sorted/=0,radius=query_radius)
          else
            g=rc%radius_neighbors_graph(q,mode=mode,sort_results=sorted/=0,radius=query_radius)
          end if
        end if
      else
        if(query_k<0)then
          if(family==3)then
            rows=rc%radius_neighbors(sq,sort_results=sorted/=0)
          else
            g=rc%radius_neighbors_graph(sq,mode=mode,sort_results=sorted/=0)
          end if
        else
          if(family==3)then
            rows=rc%radius_neighbors(sq,sort_results=sorted/=0,radius=query_radius)
          else
            g=rc%radius_neighbors_graph(sq,mode=mode,sort_results=sorted/=0,radius=query_radius)
          end if
        end if
      end if
    case(3)
      rr%metric=metric;rr%p=power
      rr%radius=fit_radius
      if(storage==0)then
        if(outputs==1)then
          call rr%fit(x,target(:,1))
        else
          call rr%fit(x,target)
        end if
      else
        if(outputs==1)then
          call rr%fit(sx,target(:,1))
        else
          call rr%fit(sx,target)
        end if
      end if
      if(mutate/=0)then
        rr%metric='invalid';rr%p=-1;rr%weights='invalid'
        rr%radius=query_radius
      end if
      if(implicit_query/=0)then
        if(query_k<0)then
          if(family==3)then
            rows=rr%radius_neighbors(sort_results=sorted/=0)
          else
            g=rr%radius_neighbors_graph(mode=mode,sort_results=sorted/=0)
          end if
        else
          if(family==3)then
            rows=rr%radius_neighbors(sort_results=sorted/=0,radius=query_radius)
          else
            g=rr%radius_neighbors_graph(mode=mode,sort_results=sorted/=0,radius=query_radius)
          end if
        end if
      else if(query_storage==0)then
        if(query_k<0)then
          if(family==3)then
            rows=rr%radius_neighbors(q,sort_results=sorted/=0)
          else
            g=rr%radius_neighbors_graph(q,mode=mode,sort_results=sorted/=0)
          end if
        else
          if(family==3)then
            rows=rr%radius_neighbors(q,sort_results=sorted/=0,radius=query_radius)
          else
            g=rr%radius_neighbors_graph(q,mode=mode,sort_results=sorted/=0,radius=query_radius)
          end if
        end if
      else
        if(query_k<0)then
          if(family==3)then
            rows=rr%radius_neighbors(sq,sort_results=sorted/=0)
          else
            g=rr%radius_neighbors_graph(sq,mode=mode,sort_results=sorted/=0)
          end if
        else
          if(family==3)then
            rows=rr%radius_neighbors(sq,sort_results=sorted/=0,radius=query_radius)
          else
            g=rr%radius_neighbors_graph(sq,mode=mode,sort_results=sorted/=0,radius=query_radius)
          end if
        end if
      end if
    end select
    if(family==0)then
      write(*,'(*(i0,1x))')shape(d)
      write(*,'(*(es26.17e3,1x))')transpose(d)
      write(*,'(*(i0,1x))')transpose(ids)
    else if(family==2)then
      write(*,'(*(i0,1x))')shape(dense)
      write(*,'(*(es26.17e3,1x))')transpose(dense)
    else
      if(family==3)then
        g%n_rows=size(rows);g%n_cols=n;nnz=0
        do i=1,size(rows);nnz=nnz+size(rows(i)%indices);end do
        if(allocated(g%indptr))deallocate(g%indptr,g%indices,g%data)
        allocate(g%indptr(g%n_rows+1),g%indices(nnz),g%data(nnz));at=1;g%indptr(1)=1
        do i=1,size(rows)
          j=size(rows(i)%indices);g%indices(at:at+j-1)=rows(i)%indices;g%data(at:at+j-1)=rows(i)%distances
          at=at+j;g%indptr(i+1)=at
        end do
      end if
      write(*,'(*(i0,1x))')g%n_rows,g%n_cols,g%nnz()
      write(*,'(*(i0,1x))')g%indptr
      write(*,'(*(i0,1x))')g%indices
      write(*,'(*(es26.17e3,1x))')g%data
    end if
    deallocate(x,q,target,labels)
  end do
end program
