program test_economy_qr
 use sklearn_common,only:dp,require
 use sklearn_economy_qr,only:economy_qr_basis
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp),allocatable::x(:,:),q(:,:),gram(:,:)
 type(ieee_status_type)::saved
 logical::before(size(ieee_all)),after(size(ieee_all))
 integer::m,n,j,mode
 do mode=1,4
  m=7;n=3
  if(mode==2)then
   m=3;n=7
  else if(mode==3)then
   m=1;n=5
  else if(mode==4)then
   m=5;n=1
  end if
  allocate(x(m,n));x=0
  q=economy_qr_basis(x);gram=matmul(transpose(q),q)
  do j=1,min(m,n)
   gram(j,j)=gram(j,j)-1
  end do
  call require(maxval(abs(gram))<1.e-13_dp,'zero QR has orthonormal economic columns')
  call require(all(shape(q)==[m,min(m,n)]),'economic QR shape')
  x=1
  call ieee_get_status(saved);call ieee_get_flag(ieee_all,before)
  q=economy_qr_basis(x);call ieee_get_flag(ieee_all,after)
  call require(all(before.eqv.after),'QR preserves caller IEEE flags')
  call ieee_set_status(saved)
  call require(maxval(abs(matmul(q,matmul(transpose(q),x))-x))<1.e-12_dp,'rank-deficient QR spans input')
  deallocate(x)
 end do
 allocate(x(0,3));q=economy_qr_basis(x)
 call require(all(shape(q)==[0,0]),'empty economic QR')
 print *,'Economy LAPACK QR shape, null basis, deficient reconstruction and IEEE: PASS'
end program
