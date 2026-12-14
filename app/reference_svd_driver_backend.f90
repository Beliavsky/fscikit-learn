program reference_svd_driver_backend
 use sklearn_common,only:dp
 use sklearn_economy_svd,only:economy_svd_right
 implicit none
 real(dp),allocatable::x(:,:),s(:),u(:,:),vt(:,:)
 character(20)::driver
 integer::n,p,ios,id
 id=0
 do
  read(*,*,iostat=ios)n,p,driver
  if(ios/=0)exit
  allocate(x(n,p));read(*,*)x
  call economy_svd_right(x,s,vt,u,lapack_driver=trim(driver))
  id=id+1;write(*,'(a,i0)')'CASE ',id
  write(*,*)size(u,1),size(s),size(vt,2)
  write(*,'(*(es25.16e3,1x))')s
  write(*,'(*(es25.16e3,1x))')u
  write(*,'(*(es25.16e3,1x))')vt
  deallocate(x)
 end do
end program
