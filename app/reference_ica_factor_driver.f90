program reference_ica_factor_driver
 use sklearn_common,only:dp
 use sklearn_ica_factorization,only:ica_svd_whitening,ica_mixing_inverse
 implicit none
 real(dp),allocatable::x(:,:),value(:,:)
 integer::n,p,k,mode,ios,id
 id=0
 do
  read(*,*,iostat=ios)n,p,k,mode
  if(ios/=0)exit
  allocate(x(n,p));read(*,*)x
  if(mode==0)then
   value=ica_svd_whitening(x,k)
  else
   value=ica_mixing_inverse(x)
  end if
  id=id+1;write(*,'(a,i0)')'CASE ',id
  write(*,*)shape(value)
  write(*,'(*(es25.16e3,1x))')value
  deallocate(x,value)
 end do
end program
