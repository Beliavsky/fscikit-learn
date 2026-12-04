program reference_logistic_cg_wolfe_driver
  use sklearn_common,only:dp
  use sklearn_logistic_newton_cg,only:logistic_cg_wolfe12
  use sklearn_glm_lbfgs,only:glm_suspend_ieee,glm_restore_ieee
  use,intrinsic::ieee_exceptions,only:ieee_all
  implicit none
  integer::u,kind,older,path
  real(dp)::x(1),direction(1),g(1),loss,old_loss,old_old,step
  logical::ok,halting(size(ieee_all)),raised(size(ieee_all))
  character(1024)::file
  call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
  read(u,*)kind,x,direction,old_old,older;close(u)
  call glm_suspend_ieee(halting,raised)
  call evaluate(x,old_loss,g)
  call logistic_cg_wolfe12(evaluate,x,direction,g,old_loss,old_old,older==1,step,loss,ok,path)
  call glm_restore_ieee(halting,raised)
  write(*,*)merge(1,0,ok),path
  write(*,'(*(es26.17e3,1x))')step,loss
contains
  subroutine evaluate(point,loss,gradient)
    real(dp),intent(in)::point(:)
    real(dp),intent(out)::loss,gradient(:)
    select case(kind)
    case(1)
      loss=.5_dp*point(1)**2;gradient=point
    case(2)
      loss=.25_dp*point(1)**4;gradient=point**3
    case(3)
      loss=point(1)**6/6;gradient=point**5
    case(4)
      loss=1.e16_dp+.5_dp*point(1)**2;gradient=point
    end select
  end subroutine
end program
