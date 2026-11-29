program extmath_sign_density_memory_probe
  use sklearn_numeric_extmath,only:svd_flip,density
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::n=100000,components=4,columns=100000000
  real(dp),allocatable::u(:,:),v(:,:)
  type(csr_matrix)::csr
  integer::i,j
  allocate(u(n,components),v(components,128));v=1
  do j=1,components;u(:,j)=-real(j,dp);end do
  call svd_flip(u,v)
  do j=1,components;call require(all(u(:,j)==j),'large SVD orientation');end do
  call require(all(v==-1).and.density(u)==1.and.density(v)==1,'large SVD density')
  csr%n_rows=n;csr%n_cols=columns
  allocate(csr%indptr(n+1),csr%indices(2*n),csr%data(2*n));csr%data=0
  do i=1,n
    csr%indptr(i)=2*i-1;csr%indices(2*i-1:2*i)=[1,columns]
  end do
  csr%indptr(n+1)=2*n+1
  call require(density(csr)==real(2*n,dp)/(real(n,dp)*columns),'large stored-zero CSR density')
  call require(all(csr%data==0).and.csr%nnz()==2*n,'large CSR density preserves storage')
  print *,'large sign/density: PASS',n,components,columns,csr%nnz()
end program
