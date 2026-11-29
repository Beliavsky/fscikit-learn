program fast_logdet_memory_probe
  use sklearn_determinant,only:fast_logdet
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::n=768
  real(dp),allocatable::a(:,:)
  real(dp)::value,expected
  integer::i
  allocate(a(n,n));a=0
  do i=1,n;a(i,i)=4;end do
  value=fast_logdet(a);expected=n*log(4._dp)
  call require(abs(value-expected)<n*epsilon(1._dp)*expected,'large diagonal log determinant')
  do i=1,n
    call require(a(i,i)==4,'large determinant diagonal preserved')
    call require(all(a(i,:i-1)==0).and.all(a(i,i+1:)==0),'large determinant off-diagonal preserved')
  end do
  print *,'large fast_logdet: PASS',n,value
end program
