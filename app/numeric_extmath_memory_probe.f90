program numeric_extmath_memory_probe
  use sklearn_numeric_extmath,only:row_norms
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::n=100000,columns=100000000
  type(csr_matrix)::x
  real(dp),allocatable::values(:)
  integer::i
  x%n_rows=n;x%n_cols=columns
  allocate(x%indptr(n+1),x%indices(2*n),x%data(2*n))
  do i=1,n
    x%indptr(i)=2*i-1;x%indices(2*i-1:2*i)=[1,columns];x%data(2*i-1:2*i)=[3._dp,4._dp]
  end do
  x%indptr(n+1)=2*n+1
  values=row_norms(x);call require(all(values==5),'large sparse row norms')
  values=row_norms(x,.true.);call require(all(values==25),'large sparse squared row norms')
  print *,'large numeric extmath CSR: PASS',n,columns,x%nnz()
end program
