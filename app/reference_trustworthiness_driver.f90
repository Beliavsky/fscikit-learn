program reference_trustworthiness_driver
 use sklearn,only:dp,trustworthiness,csr_matrix,csr_from_dense
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 real(dp),allocatable::x(:,:),z(:,:),before(:,:),old(:,:)
 real(dp)::score
 type(csr_matrix)::sx,sz,sx_before,sz_before
 integer::n,p,d,k,storage,callback,unit
 character(32)::metric
 character(512)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)n,p,d,k,storage,callback,metric
 allocate(x(n,p),z(n,d));read(unit,*)x;read(unit,*)z;close(unit)
 before=x;old=z
 if(btest(storage,0))sx=csr_from_dense(x)
 if(btest(storage,1))sz=csr_from_dense(z)
 if(btest(storage,0))sx_before=sx
 if(btest(storage,1))sz_before=sz
 if(callback==1)then
  select case(storage)
  case(0);score=trustworthiness(x,z,k,weighted_distance)
  case(1);score=trustworthiness(sx,z,k,weighted_distance)
  case(2);score=trustworthiness(x,sz,k,weighted_distance)
  case(3);score=trustworthiness(sx,sz,k,weighted_distance)
  end select
 else
  select case(storage)
  case(0);score=trustworthiness(x,z,k,trim(metric))
  case(1);score=trustworthiness(sx,z,k,trim(metric))
  case(2);score=trustworthiness(x,sz,k,trim(metric))
  case(3);score=trustworthiness(sx,sz,k,trim(metric))
  end select
 end if
 ! NaNs may occur in original features for nan_euclidean; compare storage bits.
 if(any(transfer(x,[0_int64],size(x))/=transfer(before,[0_int64],size(before))))error stop 'original input changed'
 if(any(transfer(z,[0_int64],size(z))/=transfer(old,[0_int64],size(old))))error stop 'embedding changed'
 if(btest(storage,0))then
  if(any(sx%data/=sx_before%data).or.any(sx%indices/=sx_before%indices).or.any(sx%indptr/=sx_before%indptr))error stop 'original CSR changed'
 end if
 if(btest(storage,1))then
  if(any(sz%data/=sz_before%data).or.any(sz%indices/=sz_before%indices).or.any(sz%indptr/=sz_before%indptr))error stop 'embedding CSR changed'
 end if
 write(*,'(es25.16e3)')score
contains
 real(dp)function weighted_distance(a,b)result(value)
  real(dp),intent(in)::a(:),b(:)
  integer::i
  value=0
  do i=1,size(a)
   value=value+i*abs(a(i)-b(i))
  end do
 end function
end program
