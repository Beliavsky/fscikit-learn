program reference_csc_extrema_driver
  use sklearn_common,only:dp
  use sklearn_csc,only:csc_matrix
  use sklearn_sparse_operations,only:min_max_axis
  implicit none
  type(csc_matrix)::x
  real(dp),allocatable::lo(:),hi(:)
  integer::u,v,slots,axis,ignore
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)x%n_rows,x%n_cols,slots,axis,ignore
  allocate(x%indptr(x%n_cols+1),x%indices(slots),x%data(slots));read(u,*)x%indptr
  if(slots>0)then
    read(u,*)x%indices;read(u,*)x%data
  end if
  call min_max_axis(x,axis,lo,hi,ignore/=0)
  write(v,*)size(lo),size(x%data),x%nnz()
  write(v,'(*(es26.17e3,1x))')lo
  write(v,'(*(es26.17e3,1x))')hi
  write(v,*)x%indptr
  write(v,*)x%indices
  write(v,'(*(es26.17e3,1x))')x%data
end program
