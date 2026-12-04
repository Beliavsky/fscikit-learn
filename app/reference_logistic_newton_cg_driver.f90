program reference_logistic_newton_cg_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_from_dense
  use sklearn_logistic_newton_cg,only:logistic_cg_loss_gradient,logistic_cg_hessian_product,logistic_newton_cg_solve
  implicit none
  real(dp),allocatable::x(:,:),point(:,:),g(:,:),weight(:),curve(:,:),product(:,:),direction(:,:)
  integer,allocatable::target(:)
  integer::n,p,c,intercept,storage,max_iter,i,u,n_iter
  real(dp)::tol,alpha,loss
  logical::converged
  character(1024)::path
  character(128)::message
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  read(u,*)n,p,c,intercept,storage,max_iter,tol,alpha
  allocate(x(n,p),point(c,p+intercept),g(c,p+intercept),weight(n),target(n),curve(n,c),product(c,p+intercept),direction(c,p+intercept))
  do i=1,n
    read(u,*)x(i,:)
  end do
  read(u,*)target;read(u,*)weight
  do i=1,c
    read(u,*)point(i,:)
  end do
  close(u);direction=.7_dp-point
  if(storage==0)then
    call logistic_cg_loss_gradient(point,target,weight,alpha,loss,g,dense=x,curvature=curve)
    call logistic_cg_hessian_product(curve,direction,weight,alpha,product,dense=x)
  else
    call logistic_cg_loss_gradient(point,target,weight,alpha,loss,g,sparse=csr_from_dense(x),curvature=curve)
    call logistic_cg_hessian_product(curve,direction,weight,alpha,product,sparse=csr_from_dense(x))
  end if
  write(*,'(*(es26.17e3,1x))')loss
  write(*,'(*(es26.17e3,1x))')g
  write(*,'(*(es26.17e3,1x))')product
  if(storage==0)then
    call logistic_newton_cg_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,dense=x)
  else
    call logistic_newton_cg_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,sparse=csr_from_dense(x))
  end if
  write(*,*)n_iter,merge(1,0,converged)
  write(*,'(*(es26.17e3,1x))')point
  write(*,*)trim(message)
end program
