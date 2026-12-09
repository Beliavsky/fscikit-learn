program reference_bayesian_logdet_driver
  use sklearn_common,only:dp
  use sklearn_bayesian_moments,only:bayesian_precision_logdet
  implicit none
  real(dp),allocatable::a(:,:,:),logdet(:)
  integer::p,k,kind,c,j,ios
  character(9),parameter::types(4)=[character(9)::'full','tied','diag','spherical']
  do
    read(*,*,iostat=ios)p,k,kind
    if(ios/=0)exit
    allocate(a(p,p,k),logdet(k));a=0
    do c=1,k
      read(*,*)(a(j,j,c),j=1,p)
    enddo
    call bayesian_precision_logdet(a,trim(types(kind)),logdet)
    write(*,'(*(es26.17e3,1x))')logdet
    deallocate(a,logdet)
  enddo
end program
