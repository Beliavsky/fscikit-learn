program reference_mixture_svd_driver
  use sklearn_common,only:dp,require
  use sklearn_mixture_svd,only:covariance_sample_factor
  implicit none
  real(dp),allocatable::covariance(:,:),factor(:,:),original(:,:)
  integer::p,i,ios
  do
    read(*,*,iostat=ios)p
    if(ios/=0)exit
    allocate(covariance(p,p),factor(p,p))
    do i=1,p
      read(*,*)covariance(i,:)
    end do
    original=covariance
    call covariance_sample_factor(covariance,factor)
    call require(all(covariance==original),'mixture SVD modified covariance input')
    write(*,'(*(es26.17e3,1x))')factor
    deallocate(covariance,factor)
  end do
end program
