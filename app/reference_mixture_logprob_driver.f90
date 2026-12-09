program reference_mixture_logprob_driver
  use sklearn_common,only:dp,require
  use sklearn_mixture_logprob,only:mixture_logsumexp
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  real(dp),allocatable::x(:),original(:)
  integer::n,ios
  do
    read(*,*,iostat=ios)n
    if(ios/=0)exit
    call require(n>=0,'negative likelihood-vector length')
    allocate(x(n))
    if(n>0)read(*,*)x
    original=x
    write(*,'(es26.17e3)')mixture_logsumexp(x)
    call require(all(transfer(x,[0_int64],size(x))==transfer(original,[0_int64],size(original))), &
      'normalizer modified input bits')
    deallocate(x)
  enddo
end program
