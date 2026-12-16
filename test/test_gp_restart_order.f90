program test_gp_restart_order
  use sklearn_common,only:dp,require
  use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
  use sklearn_gp_optimizer_interfaces,only:gp_objective
  use sklearn_gp_kernels,only:rbf_covariance
  implicit none
  type(gaussian_process_regressor)::reg
  type(gaussian_process_classifier)::cls
  real(dp)::x(8,1),y(8)
  integer::i,labels(8),calls=0
  x(:,1)=[(real(i-4,dp)/4,i=1,8)];y=sin(x(:,1));labels=merge(11,-7,y>0)
  reg%kernel=rbf_covariance(.8_dp);reg%optimizer='callable';reg%optimizer_function=>optimizer;reg%n_restarts_optimizer=2
  cls%kernel=reg%kernel;cls%optimizer='callable';cls%optimizer_function=>optimizer;cls%n_restarts_optimizer=2
  call reg%fit(x,y);call require(calls==3,'GPR retains initial plus restart callbacks')
  calls=0;call cls%fit(x,labels);call require(calls==3,'GPC retains initial plus restart callbacks')
  print *,'GP finite restart callback sequence: PASS'
contains
  subroutine optimizer(objective,point,bounds,theta,minimum)
    procedure(gp_objective)::objective
    real(dp),intent(in)::point(:),bounds(:,:)
    real(dp),allocatable,intent(out)::theta(:)
    real(dp),intent(out)::minimum
    calls=calls+1;theta=point;call objective(theta,minimum)
  end subroutine
end program
