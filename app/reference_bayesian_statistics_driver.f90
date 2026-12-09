program reference_bayesian_statistics_driver
  use sklearn_common,only:dp
  use sklearn_bayesian_moments,only:bayesian_gaussian_statistics
  implicit none
  real(dp),allocatable::x(:,:),resp(:,:),nk(:),means(:,:),cov(:,:,:)
  real(dp)::reg
  integer::n,p,k,kind,i,c,ios
  character(9),parameter::types(4)=[character(9)::'full','tied','diag','spherical']
  do
    read(*,*,iostat=ios)n,p,k,kind,reg
    if(ios/=0)exit
    allocate(x(n,p),resp(n,k),nk(k),means(k,p),cov(p,p,k))
    do i=1,n
      read(*,*)x(i,:)
    enddo
    do i=1,n
      read(*,*)resp(i,:)
    enddo
    call bayesian_gaussian_statistics(x,resp,reg,trim(types(kind)),nk,means,cov)
    write(*,'(*(es26.17e3,1x))')nk
    do c=1,k
      write(*,'(*(es26.17e3,1x))')means(c,:)
    enddo
    do c=1,k
      do i=1,p
        write(*,'(*(es26.17e3,1x))')cov(i,:,c)
      enddo
    enddo
    deallocate(x,resp,nk,means,cov)
  enddo
end program
