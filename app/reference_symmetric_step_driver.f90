program reference_symmetric_step_driver
  use sklearn_common,only:dp
  use sklearn_symmetric_solve,only:symmetric_step
  use sklearn_glm_lbfgs,only:glm_suspend_ieee,glm_restore_ieee
  use,intrinsic::ieee_exceptions,only:ieee_all
  implicit none
  real(dp),allocatable::h(:,:),g(:),step(:)
  real(dp)::rcond
  integer::n,i,u
  logical::ok,halting(size(ieee_all)),raised(size(ieee_all))
  character(1024)::file
  call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
  read(u,*)n;allocate(h(n,n),g(n),step(n))
  do i=1,n
    read(u,*)h(i,:)
  end do
  read(u,*)g;close(u)
  call glm_suspend_ieee(halting,raised);call symmetric_step(h,g,step,rcond,ok);call glm_restore_ieee(halting,raised)
  write(*,*)merge(1,0,ok)
  write(*,'(*(es26.17e3,1x))')rcond
  write(*,'(*(es26.17e3,1x))')step
end program
