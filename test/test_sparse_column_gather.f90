program test_sparse_column_gather
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 use sklearn_sparse_indexing,only:csr_columns
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 implicit none
 type(csr_matrix)::x,y
 integer,allocatable::ptr(:),idx(:),columns(:),expected_ptr(:),expected_idx(:)
 real(dp),allocatable::data(:),expected_data(:)
 integer::u,c,cases,n,p,k,m,j
 character(512)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
  x=csr_from_arrays(2,3,[1,3,4],[3,1,2],[5._dp,2._dp,7._dp]);y=csr_columns(x,[3,1,3])
  call require(all(y%indptr==[1,4,4]).and.all(y%indices==[1,3,2]).and.all(y%data==[5._dp,5._dp,2._dp]),'repeated CSR columns preserve nodes')
  print *,'CSR column gather native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
  read(u,*)n,p,k,m;allocate(ptr(n+1),idx(k),data(k),columns(m))
  read(u,*)ptr;read(u,*)idx;read(u,*)data;read(u,*)columns
  x=csr_from_arrays(n,p,ptr,idx,data);y=csr_columns(x,columns)
  read(u,*)k;allocate(expected_ptr(n+1),expected_idx(k),expected_data(k));read(u,*)expected_ptr;read(u,*)expected_idx;read(u,*)expected_data
  call require(y%n_rows==n.and.y%n_cols==m.and.y%nnz()==k,'gathered storage shape')
  if(any(y%indptr/=expected_ptr).or.any(y%indices/=expected_idx))then
   print *,c,n,p,m;print *,y%indices;print *,expected_idx;error stop 'gathered index order'
  end if
  do j=1,k
   if(ieee_is_nan(expected_data(j)))then
    call require(ieee_is_nan(y%data(j)),'copied NaN entry')
   else
    call require(transfer(y%data(j),0_int64)==transfer(expected_data(j),0_int64),'copied data bits')
   end if
  end do
  deallocate(ptr,idx,data,columns,expected_ptr,expected_idx,expected_data)
 end do
 close(u);print *,'SciPy CSR column references passed',cases
end program
