program reference_pca_product_driver
 use sklearn_common,only:dp
 use sklearn_pca_product,only:pca_project,pca_product,pca_source_mean
 implicit none
 real(dp),allocatable::a(:,:),b(:,:),v(:,:)
 integer::n,p,k,mode,ios,id
 id=0
 do
  read(*,*,iostat=ios)n,p,k,mode
  if(ios/=0)exit
  allocate(a(n,p),b(k,p));read(*,*)a;read(*,*)b
  if(mode==0)then
   v=pca_project(a,b)
  else
   v=pca_product(a,transpose(b))
  end if
  id=id+1;write(*,'(a,i0)')'CASE ',id
  write(*,'(*(es25.16e3,1x))')v
  write(*,'(*(es25.16e3,1x))')pca_source_mean(a)
  deallocate(a,b,v)
 end do
end program
