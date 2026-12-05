program reference_csc_median_driver
  use sklearn_common,only:dp,require
  use sklearn_csc,only:csc_matrix
  use sklearn_sparse_medians,only:csc_median_axis_0
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(csc_matrix)::x
  real(dp),allocatable::median(:)
  integer(int64),allocatable::before(:)
  integer,allocatable::ptr(:),indices(:)
  integer::u,v,n,p,slots
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)n,p,slots;x%n_rows=n;x%n_cols=p
  allocate(x%indptr(p+1),x%indices(slots),x%data(slots));read(u,*)x%indptr
  if(slots>0)then
    read(u,*)x%indices;read(u,*)x%data
  end if
  ptr=x%indptr;indices=x%indices;before=transfer(x%data,[0_int64],slots)
  median=csc_median_axis_0(x)
  call require(all(x%indptr==ptr).and.all(x%indices==indices),'CSC median mutates structure')
  call require(all(transfer(x%data,[0_int64],slots)==before),'CSC median mutates input data')
  write(v,*)size(median);write(v,'(*(es26.17e3,1x))')median
end program
