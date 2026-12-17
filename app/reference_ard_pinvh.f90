program reference_ard_pinvh
 use sklearn_common,only:dp
 use sklearn_ard_pinvh,only:ard_hermitian_inverse
 implicit none
 real(dp),allocatable::a(:,:),b(:,:)
 integer::n,i,u,v
 character(1024)::file
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 read(u,*)n;allocate(a(n,n))
 do i=1,n
  read(u,*)a(i,:)
 enddo
 close(u);b=ard_hermitian_inverse(a)
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 write(v,*)b
 close(v)
end program
