program reference_mixture_entropy_driver
  use sklearn_common,only:dp
  use sklearn_mixture_logprob,only:mixture_entropy
  implicit none
  real(dp),allocatable::x(:,:)
  integer::n,k,i,ios
  do
    read(*,*,iostat=ios)n,k
    if(ios/=0)exit
    allocate(x(n,k))
    do i=1,n
      if(k>0)read(*,*)x(i,:)
    enddo
    write(*,'(es26.17e3)')mixture_entropy(x)
    deallocate(x)
  enddo
end program
