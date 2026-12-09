program reference_bayesian_logprob_driver
  use sklearn_common,only:dp
  use sklearn_bayesian_moments,only:bayesian_gaussian_log_prob
  implicit none
  real(dp),allocatable::x(:,:),means(:,:),chol(:,:,:),values(:,:)
  integer::n,p,k,kind,i,c,ios
  character(9),parameter::types(4)=[character(9)::'full','tied','diag','spherical']
  do
    read(*,*,iostat=ios)n,p,k,kind
    if(ios/=0)exit
    allocate(x(n,p),means(k,p),chol(p,p,k))
    do i=1,n
      read(*,*)x(i,:)
    enddo
    do c=1,k
      read(*,*)means(c,:)
    enddo
    do c=1,k
      do i=1,p
        read(*,*)chol(i,:,c)
      enddo
    enddo
    values=bayesian_gaussian_log_prob(x,means,chol,trim(types(kind)))
    write(*,'(2(i8,1x))')n,k
    do i=1,n
      write(*,'(*(es26.17e3,1x))')values(i,:)
    enddo
    deallocate(x,means,chol,values)
  enddo
end program
