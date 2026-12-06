! Typed counterpart of sklearn's callable GP optimizer/objective contract.
! Original Fortran interfaces are MIT; sklearn BSD attribution is retained.
module sklearn_gp_optimizer_interfaces
  use sklearn_common,only:dp
  implicit none
  private
  public::gp_objective,gp_optimizer
  abstract interface
    subroutine gp_objective(theta,value,gradient)
      import dp
      real(dp),intent(in)::theta(:)
      real(dp),intent(out)::value
      real(dp),allocatable,optional,intent(out)::gradient(:)
    end subroutine
    subroutine gp_optimizer(objective,initial_theta,bounds,theta_opt,minimum)
      import dp,gp_objective
      procedure(gp_objective)::objective
      real(dp),intent(in)::initial_theta(:),bounds(:,:)
      real(dp),allocatable,intent(out)::theta_opt(:)
      real(dp),intent(out)::minimum
    end subroutine
  end interface
end module
