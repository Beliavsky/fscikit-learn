program reference_economy_qr_driver
 use sklearn_common,only:dp
 use sklearn_economy_qr,only:economy_qr_basis
 implicit none
 real(dp),allocatable::x(:,:),q(:,:)
 integer::n,p,ios,id
 id=0
 do
  read(*,*,iostat=ios)n,p
  if(ios/=0)exit
  allocate(x(n,p));read(*,*)x;q=economy_qr_basis(x)
  id=id+1;write(*,'(a,i0)')'CASE ',id
  write(*,*)size(q,1),size(q,2)
  write(*,'(*(es25.16e3,1x))')q
  deallocate(x)
 end do
end program
