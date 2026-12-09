program reference_bayesian_covariance_driver
  use sklearn_common,only:dp
  use sklearn_bayesian_moments,only:bayesian_wishart_covariances
  implicit none
  real(dp),allocatable::nk(:),mp(:),mean(:),prior(:,:),sk(:,:,:),xk(:,:),cov(:,:,:),degrees(:)
  real(dp)::mprior,dprior
  integer::k,p,kind,i,c,ios
  character(9),parameter::types(4)=[character(9)::'full','tied','diag','spherical']
  do
    read(*,*,iostat=ios)k,p,kind
    if(ios/=0)exit
    allocate(nk(k),mp(k),mean(p),prior(p,p),sk(p,p,k),xk(k,p),cov(p,p,k),degrees(k))
    read(*,*)mprior,dprior
    read(*,*)nk
    read(*,*)mp
    read(*,*)mean
    do i=1,p
      read(*,*)prior(i,:)
    enddo
    do c=1,k
      do i=1,p
        read(*,*)sk(i,:,c)
      enddo
    enddo
    do i=1,k
      read(*,*)xk(i,:)
    enddo
    call bayesian_wishart_covariances(prior,sk,nk,mp,mprior,dprior,xk,mean,trim(types(kind)),cov,degrees)
    write(*,'(*(es26.17e3,1x))')degrees
    do c=1,k
      do i=1,p
        write(*,'(*(es26.17e3,1x))')cov(i,:,c)
      enddo
    enddo
    deallocate(nk,mp,mean,prior,sk,xk,cov,degrees)
  enddo
end program
