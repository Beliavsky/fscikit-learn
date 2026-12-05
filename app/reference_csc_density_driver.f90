program reference_csc_density_driver
  use sklearn_common,only:dp
  use sklearn_csc,only:csc_matrix
  use sklearn_numeric_extmath,only:density
  implicit none
  type(csc_matrix)::x
  integer::u,v,slots,mode,active
  real(dp)::value
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)x%n_rows,x%n_cols,slots,mode,active
  allocate(x%indptr(x%n_cols+1),x%indices(slots),x%data(slots))
  if(mode==0)then
    read(u,*)x%indptr
    if(slots>0)then
      read(u,*)x%indices;read(u,*)x%data
    end if
  else
    x%indptr=active+1;x%indptr(1)=1;x%indices=1;x%data=0
  end if
  value=density(x)
  write(v,'(es26.17e3)')value
  write(v,*)size(x%data),x%nnz()
  if(mode==0)then
    write(v,*)x%indptr;write(v,*)x%indices
    write(v,'(*(es26.17e3,1x))')x%data
  else
    write(v,*)all(x%indptr(2:)==active+1).and.x%indptr(1)==1.and.all(x%indices==1).and.all(x%data==0)
  end if
end program
