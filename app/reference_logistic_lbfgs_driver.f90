program reference_logistic_lbfgs_driver
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_from_dense
  use sklearn_logistic_lbfgs,only:logistic_loss_gradient,logistic_lbfgs_solve,logistic_raw_prediction
  implicit none
  real(dp),allocatable::x(:,:),point(:,:),g(:,:),weight(:),raw(:,:)
  integer,allocatable::target(:)
  integer::n,p,c,intercept,storage,max_iter,mode,i,u,n_iter
  real(dp)::tol,alpha,loss
  logical::converged
  character(1024)::path
  character(128)::message
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  read(u,*)n,p,c,intercept,storage,max_iter,tol,alpha,mode
  allocate(x(n,p),point(c,p+intercept),g(c,p+intercept),weight(n),target(n),raw(n,c))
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
    call logistic_loss_gradient(point,target,weight,alpha,loss,g,dense=x)
  else
    call logistic_raw_prediction(point,raw,sparse=csr_from_dense(x))
    call logistic_loss_gradient(point,target,weight,alpha,loss,g,sparse=csr_from_dense(x))
  end if
  write(*,'(*(es26.17e3,1x))')loss
  write(*,'(*(es26.17e3,1x))')g
  write(*,'(*(es26.17e3,1x))')raw
  if(mode==1)then
    if(storage==0)then
      call logistic_lbfgs_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,dense=x)
    else
      call logistic_lbfgs_solve(point,target,weight,alpha,tol,max_iter,n_iter,converged,message,sparse=csr_from_dense(x))
    end if
    write(*,*)n_iter,merge(1,0,converged)
    write(*,'(*(es26.17e3,1x))')point
    write(*,*)trim(message)
  end if
end program
