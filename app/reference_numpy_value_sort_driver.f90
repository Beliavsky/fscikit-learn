program reference_numpy_value_sort_driver
  use sklearn_common,only:dp
  use sklearn_numpy_value_sort,only:numpy_value_sort
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp),allocatable::values(:)
  type(ieee_status_type)::status
  character(1024)::path
  integer::u,v,cases,case,n
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  read(u,*)cases
  do case=1,cases
    read(u,*)n;allocate(values(n))
    if(n>0)read(u,*)values
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call numpy_value_sort(values)
    call ieee_set_status(status)
    write(v,*)n
    write(v,'(*(es26.17e3,1x))')values
    deallocate(values)
  end do
end program
