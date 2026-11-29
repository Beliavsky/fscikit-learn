program sparse_operations_memory_probe
  use sklearn_sparse_operations,only:min_max_axis,inplace_row_scale
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::rows=100000,cols=100000000
  integer::i
  integer,allocatable::ptr(:),indices(:)
  real(dp),allocatable::data(:),scales(:),lo(:),hi(:)
  type(csr_matrix)::x
  allocate(ptr(rows+1),indices(3*rows),data(3*rows),scales(rows))
  do i=1,rows
    ptr(i)=3*i-2;indices(3*i-2:3*i)=[cols,1,cols];data(3*i-2:3*i)=[2._dp,-1._dp,3._dp]
  end do
  ptr(rows+1)=3*rows+1;scales=2;x=csr_from_arrays(rows,cols,ptr,indices,data)
  call inplace_row_scale(x,scales)
  call require(x%nnz()==3*rows.and.all(x%data(3:3*rows:3)==6),'large raw scales')
  call min_max_axis(x,1,lo,hi)
  call require(x%nnz()==2*rows.and.all(lo==-2).and.all(hi==10),'large canonical row extrema')
  call require(all(x%indices(1:2*rows:2)==1).and.all(x%indices(2:2*rows:2)==cols),'large sorted indices')
  call require(all(x%indptr==[(2*i-1,i=1,rows+1)]),'large compact pointers')
  print *,'large sparse operations: PASS',rows,cols,3*rows,2*rows
end program
