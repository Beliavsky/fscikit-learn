program reference_covariance_queries
 use sklearn_common,only:dp,require
 use sklearn_covariance,only:empirical_covariance,shrunk_covariance,ledoit_wolf,oas,graphical_lasso,graphical_lasso_cv
 implicit none
 class(empirical_covariance),allocatable::m
 real(dp),allocatable::x(:,:),v(:),precision(:,:)
 integer::kind,p,n,stored,ios,i
 do
  read(*,*,iostat=ios)kind,p,n,stored
  if(ios/=0)exit
  select case(kind)
  case(1);allocate(empirical_covariance::m)
  case(2);allocate(shrunk_covariance::m)
  case(3);allocate(ledoit_wolf::m)
  case(4);allocate(oas::m)
  case(5);allocate(graphical_lasso::m)
  case(6);allocate(graphical_lasso_cv::m)
  case default;call require(.false.,'invalid covariance query class')
  end select
  allocate(m%location_(p),m%covariance_(p,p),m%precision_(p,p),x(n,p))
  read(*,*)m%location_
  do i=1,p
   read(*,*)m%covariance_(i,:)
  end do
  do i=1,p
   read(*,*)m%precision_(i,:)
  end do
  do i=1,n
   read(*,*)x(i,:)
  end do
  m%store_precision=stored==1
  precision=m%get_precision();v=m%mahalanobis(x)
  print '(*(es26.17e3,1x))',v
  do i=1,p
   print '(*(es26.17e3,1x))',precision(i,:)
  end do
  deallocate(m,x,v,precision)
 end do
end program
