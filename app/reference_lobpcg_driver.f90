program reference_lobpcg_driver
  use sklearn_common,only:dp
  use sklearn_lobpcg,only:lobpcg_standard
  implicit none
  real(dp),allocatable::a(:,:),initial(:,:),values(:),vectors(:,:),residuals(:)
  real(dp)::tol
  integer::n,k,max_iter,info,iterations,i,unit
  character(1024)::path
  call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
  read(unit,*)n,k,tol,max_iter;allocate(a(n,n),initial(n,k))
  do i=1,n
    read(unit,*)a(i,:)
  end do
  do i=1,n
    read(unit,*)initial(i,:)
  end do
  close(unit);call lobpcg_standard(a,initial,values,vectors,tol,max_iter,info,residuals,iterations)
  write(*,*)info,iterations
  write(*,'(*(es26.17e3,1x))')values
  write(*,'(*(es26.17e3,1x))')vectors
  write(*,'(*(es26.17e3,1x))')residuals
end program
