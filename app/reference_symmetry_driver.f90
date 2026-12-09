program reference_symmetry_driver
  use sklearn_common,only:dp
  use sklearn_symmetry,only:check_symmetric
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix
  implicit none
  type(csr_matrix)::x,y
  type(csc_matrix)::c,d
  real(dp),allocatable::a(:,:),b(:,:)
  integer,allocatable::ptr(:),idx(:)
  real(dp),allocatable::values(:)
  real(dp)::tol
  integer::mode,n,m,count,warn,fail,ios,i,j,outer
  logical::symmetric
  do
    read(*,*,iostat=ios)mode,n,m,count,tol,warn,fail
    if(ios<0)exit
    if(ios/=0)error stop 'invalid symmetry input frame'
    if(mode==1)then
      allocate(a(n,m))
      if(n*m>0)read(*,*)((a(i,j),j=1,m),i=1,n)
      b=check_symmetric(a,tol,raise_warning=warn/=0,raise_exception=fail/=0,was_symmetric=symmetric)
      write(*,*)merge(1,0,symmetric),n,m,n*m
      do i=1,n
        write(*,'(*(es26.17e3,1x))')b(i,:)
      enddo
      deallocate(a)
    else
      outer=n;if(mode==3)outer=m
      allocate(ptr(outer+1),idx(count),values(count))
      read(*,*)ptr
      if(count>0)then
        read(*,*)idx
        read(*,*)values
      endif
      if(mode==2)then
        x%n_rows=n;x%n_cols=m;x%indptr=ptr;x%indices=idx;x%data=values
        y=check_symmetric(x,tol,raise_warning=warn/=0,raise_exception=fail/=0,was_symmetric=symmetric)
        write(*,*)merge(1,0,symmetric),n,m,y%nnz()
        write(*,*)y%indptr
        write(*,*)y%indices
        write(*,'(*(es26.17e3,1x))')y%data
      else if(mode==3)then
        c%n_rows=n;c%n_cols=m;c%indptr=ptr;c%indices=idx;c%data=values
        d=check_symmetric(c,tol,raise_warning=warn/=0,raise_exception=fail/=0,was_symmetric=symmetric)
        write(*,*)merge(1,0,symmetric),n,m,d%nnz()
        write(*,*)d%indptr
        write(*,*)d%indices
        write(*,'(*(es26.17e3,1x))')d%data
      else
        error stop 'invalid symmetry mode'
      endif
      deallocate(ptr,idx,values)
    endif
  enddo
end program
