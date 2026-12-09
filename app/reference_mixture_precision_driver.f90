program reference_mixture_precision_driver
  use sklearn_common,only:dp
  use sklearn_mixture_precision,only:mixture_cholesky_factor,mixture_precision_factor
  implicit none
  real(dp),allocatable::a(:,:),l(:,:),pc(:,:),p(:,:)
  integer::n,i,info,ios
  do
    read(*,*,iostat=ios)n
    if(ios/=0)exit
    allocate(a(n,n),l(n,n),pc(n,n),p(n,n))
    do i=1,n
      read(*,*)a(i,:)
    enddo
    call mixture_cholesky_factor(a,l,info)
    write(*,'(i0)')info
    if(info==0)then
      call mixture_precision_factor(a,pc,p,info)
      if(info/=0)error stop 'mixture precision factor status changed'
      do i=1,n
        write(*,'(*(es26.17e3,1x))')l(i,:)
      enddo
      do i=1,n
        write(*,'(*(es26.17e3,1x))')pc(i,:)
      enddo
      do i=1,n
        write(*,'(*(es26.17e3,1x))')p(i,:)
      enddo
    endif
    deallocate(a,l,pc,p)
  enddo
end program
