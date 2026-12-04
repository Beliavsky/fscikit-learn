program reference_pca_sparse_driver
  use sklearn_common,only:dp
  use sklearn_decomposition,only:pca
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(pca)::model
  type(csr_matrix)::x,query
  real(dp),allocatable::dense(:,:),z(:,:),projection(:,:),inverse(:,:),covariance(:,:),precision(:,:),scores(:)
  character(1024)::filename
  integer::u,n,p,m,k,mode,solver,whiten,seed,operation,dense_fit,dense_query,probability,nz,qz
  real(dp)::tolerance,fraction
  call get_command_argument(1,filename)
  if(trim(filename)=='--memory-tall')then
    call memory_case(200000,4096);stop
  else if(trim(filename)=='--memory-wide')then
    call memory_case(4096,200000);stop
  end if
  open(newunit=u,file=trim(filename),status='old',action='read')
  read(u,*)n,p,m,k,mode,solver,whiten,seed,tolerance,fraction,operation,dense_fit,dense_query,probability,nz,qz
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
  model%n_components=k;model%whiten=whiten/=0;model%random_state=seed;model%tol=tolerance
  model%variance_fraction=fraction
  select case(mode)
  case(1);model%dimension_mode='variance'
  case(2);model%dimension_mode='mle'
  case(3);model%dimension_mode='zero'
  end select
  select case(solver)
  case(0);model%svd_solver='auto'
  case(1);model%svd_solver='arpack'
  case(2);model%svd_solver='covariance_eigh'
  case(3);model%svd_solver='full'
  case(4);model%svd_solver='randomized'
  end select
  if(dense_fit/=0)then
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
  if(dense_query/=0)then
    projection=model%transform(query%to_dense())
  else
    projection=model%transform(query)
  end if
  if(dense_query/=0)then
    inverse=model%inverse_transform(projection)
  else
    inverse=model%inverse_transform(csr_from_dense(projection))
  end if
  covariance=model%get_covariance()
  write(*,*)trim(model%fit_svd_solver_),model%n_samples_,model%n_features_in_,model%n_components_,model%noise_variance_
  write(*,*)model%mean_
  write(*,*)model%components_
  write(*,*)model%singular_values_
  write(*,*)model%explained_variance_
  write(*,*)model%explained_variance_ratio_
  write(*,*)z
  write(*,*)projection
  write(*,*)inverse
  write(*,*)covariance
  if(probability/=0)then
    precision=model%get_precision();scores=model%score_samples(query%to_dense())
    write(*,*)precision
    write(*,*)scores
    write(*,*)model%score(query%to_dense())
  end if
contains
  subroutine memory_case(n,p)
    integer,intent(in)::n,p
    type(csr_matrix)::a,q
    type(pca)::fitted
    real(dp),allocatable::projected(:,:)
    integer::i,j
    a%n_rows=n;a%n_cols=p
    allocate(a%indptr(n+1),a%indices(n),a%data(n))
    do i=1,n
      j=mod(i-1,p)+1;a%indptr(i)=i;a%indices(i)=j;a%data(i)=1._dp/(1+j)
    end do
    a%indptr(n+1)=n+1
    q%n_rows=3;q%n_cols=p;q%indptr=[1,2,3,4];q%indices=a%indices(:3);q%data=a%data(:3)
    fitted%svd_solver='auto';fitted%n_components=3;fitted%random_state=7
    call fitted%fit(a);projected=fitted%transform(q)
    write(*,*)trim(fitted%fit_svd_solver_),fitted%n_samples_,fitted%n_features_in_,fitted%n_components_
    write(*,*)sum(fitted%mean_),sum(fitted%explained_variance_),fitted%noise_variance_
    write(*,*)fitted%singular_values_
    write(*,*)fitted%explained_variance_ratio_
    write(*,*)projected
    write(*,*)sum(fitted%components_**2,dim=2)
    print *,'Sparse PCA linear-workspace: PASS'
  end subroutine
end program
