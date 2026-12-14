program reference_factor_polar_driver
  use sklearn_common,only:dp
  use sklearn_factor_rotation,only:factor_ortho_rotation
  use,intrinsic::ieee_exceptions
  implicit none
  real(dp),allocatable::loadings(:,:),components(:,:),rotation(:,:)
  real(dp)::tol
  integer::input,output,p,k,kind,limit,it
  logical::converged,flags(size(ieee_all)),modes(size(ieee_all)),now_flags(size(ieee_all)),now_modes(size(ieee_all))
  character(1024)::path
  character(16)::method
  call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
  read(input,*)p,k,kind,limit,tol;allocate(loadings(p,k));read(input,*)loadings;close(input)
  method='varimax';if(kind==1)method='quartimax'
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call factor_ortho_rotation(loadings,method,components,rotation,it,converged,tol,limit)
  call ieee_get_flag(ieee_all,now_flags);call ieee_get_halting_mode(ieee_all,now_modes)
  if(.not.all(flags.eqv.now_flags).or..not.all(modes.eqv.now_modes))error stop 'polar rotation changed IEEE state'
  call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
  write(output,*)it,merge(1,0,converged)
  write(output,'(*(es25.16e3,1x))')components
  write(output,'(*(es25.16e3,1x))')rotation
  close(output)
end program
