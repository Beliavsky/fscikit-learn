program stable_cumsum_memory_probe
  use sklearn_cumulative,only:stable_cumsum
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  integer,parameter::n=1000000,rows=1000,columns=1000
  integer(int64),allocatable::integers(:)
  real(dp),allocatable::prefix(:),x(:,:),matrix(:,:)
  integer::i,j
  logical::bad
  allocate(integers(n));integers=1
  call stable_cumsum(integers,prefix,unstable=bad)
  call require(.not.bad.and.size(prefix)==n,'large int64 cumulative shape/stability')
  do i=1,n;call require(prefix(i)==real(i,dp),'large int64 cumulative value');end do
  call require(all(integers==1),'large int64 input preserved')
  deallocate(integers,prefix);allocate(x(rows,columns));x=1
  call stable_cumsum(x,prefix,unstable=bad)
  call require(.not.bad.and.size(prefix)==n,'large matrix flattened stability')
  do i=1,n;call require(prefix(i)==real(i,dp),'large matrix flattened prefix');end do
  deallocate(prefix)
  call stable_cumsum(x,matrix,axis=0,unstable=bad)
  call require(.not.bad,'large first-axis stability')
  do i=1,rows;call require(all(matrix(i,:)==real(i,dp)),'large first-axis prefixes');end do
  call stable_cumsum(x,matrix,axis=1,unstable=bad)
  call require(.not.bad,'large second-axis stability')
  do j=1,columns;call require(all(matrix(:,j)==real(j,dp)),'large second-axis prefixes');end do
  call require(all(x==1),'large matrix input preserved')
  print *,'large stable_cumsum: PASS',n,rows,columns
end program
