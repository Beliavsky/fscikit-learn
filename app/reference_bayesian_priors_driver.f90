program reference_bayesian_priors_driver
  use sklearn_common,only:dp
  use sklearn_bayesian_moments,only:bayesian_data_priors
  implicit none
  real(dp),allocatable::x(:,:),mean(:),cov(:,:)
  integer::n,p,kind,i,ios
  character(9),parameter::types(4)=[character(9)::'full','tied','diag','spherical']
  do
    read(*,*,iostat=ios)n,p,kind
    if(ios/=0)exit
    allocate(x(n,p),mean(p),cov(p,p))
    do i=1,n
      read(*,*)x(i,:)
    enddo
    call bayesian_data_priors(x,trim(types(kind)),mean,cov)
    write(*,'(*(es26.17e3,1x))')mean
    do i=1,p
      write(*,'(*(es26.17e3,1x))')cov(i,:)
    enddo
    deallocate(x,mean,cov)
  enddo
end program
