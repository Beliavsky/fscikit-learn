program reference_csc_norms_driver
  use sklearn_common,only:dp
  use sklearn_csc,only:csc_matrix
  use sklearn_numeric_extmath,only:row_norms
  implicit none
  type(csc_matrix)::x
  real(dp),allocatable::norms(:),squares(:)
  integer::u,v,slots
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)x%n_rows,x%n_cols,slots
  allocate(x%indptr(x%n_cols+1),x%indices(slots),x%data(slots));read(u,*)x%indptr
  if(slots>0)then
    read(u,*)x%indices;read(u,*)x%data
  end if
  norms=row_norms(x);squares=row_norms(x,squared=.true.)
  write(v,*)size(norms),size(x%data),x%nnz()
  write(v,'(*(es26.17e3,1x))')norms
  write(v,'(*(es26.17e3,1x))')squares
  write(v,*)x%indptr;write(v,*)x%indices
  write(v,'(*(es26.17e3,1x))')x%data
end program
