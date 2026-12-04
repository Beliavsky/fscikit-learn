program reference_truncated_arpack_driver
  use sklearn_common,only:dp
  use sklearn_decomposition,only:truncated_svd
  use sklearn_sparse,only:csr_matrix
  implicit none
  type(truncated_svd)::model
  type(csr_matrix)::x,query
  real(dp),allocatable::dense(:,:),z(:,:),training(:,:),projected(:,:),inverse(:,:)
  character(1024)::filename
  integer::u,n,p,m,k,seed,fit_dense,query_dense,operation,nz,qz
  real(dp)::tol
  call get_command_argument(1,filename)
  if(trim(filename)=='--memory-tall')then
    call memory_case(200000,4096);stop
  else if(trim(filename)=='--memory-wide')then
    call memory_case(4096,200000);stop
  end if
  open(newunit=u,file=trim(filename),status='old',action='read')
  read(u,*)n,p,m,k,seed,tol,fit_dense,query_dense,operation,nz,qz
  x%n_rows=n;x%n_cols=p;query%n_rows=m;query%n_cols=p
  allocate(x%indptr(n+1),x%indices(nz),x%data(nz),query%indptr(m+1),query%indices(qz),query%data(qz))
  read(u,*)x%indptr
  if(nz>0)then
    read(u,*)x%indices;read(u,*)x%data
  end if
  read(u,*)query%indptr
  if(qz>0)then
    read(u,*)query%indices;read(u,*)query%data
  end if
  close(u)
  model%algorithm='arpack';model%n_components=k;model%tol=tol;model%random_state=seed
  if(fit_dense/=0)then
    dense=x%to_dense()
    if(operation/=0)then
      z=model%fit_transform(dense)
    else
      call model%fit(dense);z=model%transform(x)
    end if
  else
    if(operation/=0)then
      z=model%fit_transform(x)
    else
      call model%fit(x);z=model%transform(x)
    end if
  end if
  training=model%transform(x)
  if(query_dense/=0)then
    projected=model%transform(query%to_dense())
  else
    projected=model%transform(query)
  end if
  inverse=model%inverse_transform(projected)
  write(*,*)model%n_features_in_,model%n_components_
  write(*,*)model%components_
  write(*,*)model%singular_values_
  write(*,*)model%explained_variance_
  write(*,*)model%explained_variance_ratio_
  write(*,*)z
  write(*,*)training
  write(*,*)projected
  write(*,*)inverse
contains
  subroutine memory_case(n,p)
    integer,intent(in)::n,p
    type(csr_matrix)::a,q
    type(truncated_svd)::fitted
    real(dp),allocatable::projection(:,:)
    integer::i,j
    a%n_rows=n;a%n_cols=p;allocate(a%indptr(n+1),a%indices(n),a%data(n))
    do i=1,n
      j=mod(i-1,p)+1;a%indptr(i)=i;a%indices(i)=j;a%data(i)=1._dp/(1+j)
    end do
    a%indptr(n+1)=n+1;q%n_rows=3;q%n_cols=p
    q%indptr=[1,2,3,4];q%indices=a%indices(:3);q%data=a%data(:3)
    fitted%algorithm='arpack';fitted%n_components=3;fitted%random_state=7
    call fitted%fit(a);projection=fitted%transform(q)
    write(*,*)fitted%n_features_in_,fitted%n_components_
    write(*,*)fitted%singular_values_
    write(*,*)fitted%explained_variance_
    write(*,*)fitted%explained_variance_ratio_
    write(*,*)projection
    print *,'TruncatedSVD linear-workspace: PASS'
  end subroutine
end program
