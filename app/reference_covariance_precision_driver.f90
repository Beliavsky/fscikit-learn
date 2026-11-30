program reference_covariance_precision_driver
 use sklearn_common,only:dp,require
 use sklearn_covariance,only:empirical_covariance,shrunk_covariance,ledoit_wolf,oas
 implicit none
 class(empirical_covariance),allocatable::model
 real(dp),allocatable::x(:,:),query(:,:),precision(:,:),comparison(:,:)
 integer::kind,n,p,nq,center,stored,ios,i,j,scaling,squared
 character(9)::norm
 do
  read(*,*,iostat=ios)kind,n,p,nq,center,stored
  if(ios/=0)exit
  allocate(x(n,p),query(nq,p),comparison(p,p))
  do i=1,n
   read(*,*)x(i,:)
  end do
  do i=1,nq
   read(*,*)query(i,:)
  end do
  select case(kind)
  case(1);allocate(empirical_covariance::model)
  case(2);allocate(shrunk_covariance::model)
  case(3);allocate(ledoit_wolf::model)
  case(4);allocate(oas::model)
  case default;call require(.false.,'invalid covariance precision model')
  end select
  model%assume_centered=center==1;model%store_precision=stored/=1
  call model%fit(x)
  model%store_precision=stored==1;call model%fit(x)
  precision=model%get_precision()
  print *,merge(1,0,allocated(model%precision_))
  print '(*(es26.17e3,1x))',model%location_
  do i=1,p
   print '(*(es26.17e3,1x))',model%covariance_(i,:)
  end do
  do i=1,p
   print '(*(es26.17e3,1x))',precision(i,:)
  end do
  print '(*(es26.17e3,1x))',model%mahalanobis(query)
  print '(*(es26.17e3,1x))',model%score(query)
  comparison=model%covariance_
  do i=1,p
   do j=1,p
    comparison(i,j)=comparison(i,j)+real(i-j+1,dp)/10
   end do
  end do
  do j=1,2
   norm='frobenius';if(j==2)norm='spectral'
   do scaling=0,1
    do squared=0,1
     print '(*(es26.17e3,1x))',model%error_norm(comparison,trim(norm),scaling==1,squared==1)
    end do
   end do
  end do
  deallocate(model,x,query,comparison,precision)
 end do
end program
