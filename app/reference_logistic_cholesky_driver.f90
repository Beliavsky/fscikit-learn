program reference_logistic_cholesky_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_from_dense
  use sklearn_logistic_lbfgs,only:logistic_raw_prediction
  use sklearn_logistic_newton_cg,only:logistic_cg_loss_gradient
  use sklearn_logistic_newton_cholesky,only:logistic_cholesky_gradient_hessian,logistic_newton_cholesky_solve
  implicit none
  real(dp),allocatable::x(:,:),point(:,:),g(:,:),weight(:),raw(:,:),h(:,:)
  integer,allocatable::target(:)
  integer::n,p,c,intercept,storage,max_iter,i,u,n_iter
  real(dp)::tol,alpha,loss
  logical::converged,warning
  character(1024)::path
  character(128)::message
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  read(u,*)n,p,c,intercept,storage,max_iter,tol,alpha
  allocate(x(n,p),point(c,p+intercept),g(c,p+intercept),weight(n),target(n),raw(n,c),h(c*(p+intercept),c*(p+intercept)))
  do i=1,n
    read(u,*)x(i,:)
  end do
  read(u,*)target;read(u,*)weight
  do i=1,c
    read(u,*)point(i,:)
  end do
  close(u)
  if(storage==0)then
    call logistic_raw_prediction(point,raw,dense=x)
    call logistic_cg_loss_gradient(point,target,weight,alpha,loss,g,dense=x,raw_prediction=raw)
    call logistic_cholesky_gradient_hessian(point,raw,target,weight,alpha,g,h,warning,dense=x)
  else
    call logistic_raw_prediction(point,raw,sparse=csr_from_dense(x))
    call logistic_cg_loss_gradient(point,target,weight,alpha,loss,g,sparse=csr_from_dense(x),raw_prediction=raw)
    call logistic_cholesky_gradient_hessian(point,raw,target,weight,alpha,g,h,warning,sparse=csr_from_dense(x))
  end if
  write(*,'(*(es26.17e3,1x))')loss
  write(*,'(*(es26.17e3,1x))')g
  write(*,*)merge(1,0,warning)
  write(*,'(*(es26.17e3,1x))')h
  if(storage==0)then
    call logistic_newton_cholesky_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,dense=x)
  else
    call logistic_newton_cholesky_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,sparse=csr_from_dense(x))
  end if
  write(*,*)n_iter,merge(1,0,converged),merge(1,0,index(message,'->L-BFGS')>0)
  write(*,'(*(es26.17e3,1x))')point
  write(*,*)trim(message)
end program
