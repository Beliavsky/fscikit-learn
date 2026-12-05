program reference_csc_square_driver
  use sklearn_common,only:dp
  use sklearn_csc,only:csc_matrix
  use sklearn_safe_square,only:safe_sqr,safe_sqr_inplace
  implicit none
  type(csc_matrix)::x,y
  integer::u,v,slots,copy
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)x%n_rows,x%n_cols,slots,copy
  allocate(x%indptr(x%n_cols+1),x%indices(slots),x%data(slots));read(u,*)x%indptr
  if(slots>0)then
    read(u,*)x%indices;read(u,*)x%data
  end if
  if(copy/=0)then
    y=safe_sqr(x)
  else
    call safe_sqr_inplace(x);y=x
  end if
  call emit(x);call emit(y)
contains
  subroutine emit(z)
    type(csc_matrix),intent(in)::z
    write(v,*)size(z%data),z%nnz()
    write(v,*)z%indptr;write(v,*)z%indices
    write(v,'(*(es26.17e3,1x))')z%data
  end subroutine
end program
