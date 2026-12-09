program reference_bayesian_tied_moments_driver
  use sklearn_common,only:dp
  use sklearn_bayesian_moments,only:bayesian_tied_covariance
  implicit none
  real(dp),allocatable::nk(:),mp(:),mean(:),prior(:,:),sk(:,:),xk(:,:),cov(:,:)
  real(dp)::mprior,dprior,degrees
  integer::k,p,i,ios
  do
    read(*,*,iostat=ios)k,p
    if(ios/=0)exit
    allocate(nk(k),mp(k),mean(p),prior(p,p),sk(p,p),xk(k,p),cov(p,p))
    read(*,*)mprior,dprior
    read(*,*)nk
    read(*,*)mp
    read(*,*)mean
    do i=1,p
      read(*,*)prior(i,:)
    enddo
    do i=1,p
      read(*,*)sk(i,:)
    enddo
    do i=1,k
      read(*,*)xk(i,:)
    enddo
    call bayesian_tied_covariance(prior,sk,nk,mp,mprior,dprior,xk,mean,cov,degrees)
    write(*,'(es26.17e3)')degrees
    do i=1,p
      write(*,'(*(es26.17e3,1x))')cov(i,:)
    enddo
    deallocate(nk,mp,mean,prior,sk,xk,cov)
  enddo
end program
