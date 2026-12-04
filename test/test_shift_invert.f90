program test_shift_invert
  use sklearn_common,only:dp,require
  use sklearn_shift_invert,only:dense_shift_invert
  implicit none
  integer,parameter::n=64,k=3
  real(dp)::a(n,n),initial(n),expected(k)
  real(dp),allocatable::values(:),vectors(:,:),residual(:,:)
  integer::i,info,factor_info
  a=0
  do i=1,n
    a(i,i)=2;initial(i)=sin(real(i,dp))
    if(i<n)then
      a(i,i+1)=-1;a(i+1,i)=-1
    end if
  end do
  do i=1,k
    expected(i)=2-2*cos(acos(-1._dp)*i/(n+1))
  end do
  call dense_shift_invert(a,k,initial,-.5_dp,0._dp,values,vectors,info,factor_info)
  call require(info==0.and.factor_info==0,'dense LU shift-invert converges')
  call require(maxval(abs(values-expected))<1.e-12_dp,'dense shift-invert analytical tridiagonal spectrum')
  residual=matmul(a,vectors)-vectors*spread(values,1,n)
  call require(maxval(abs(residual))<1.e-11_dp,'dense shift-invert original residuals')
  call dense_shift_invert(-a,k,initial,1._dp,0._dp,values,vectors,info,factor_info)
  call require(info==0.and.maxval(abs(values+expected(k:1:-1)))<1.e-12_dp,'negative Laplacian sigma=1')
  a=0
  do i=1,n
    a(i,i)=1
  end do
  call dense_shift_invert(a,k,initial,1._dp,0._dp,values,vectors,info,factor_info)
  call require(info<0.and.factor_info>0.and.size(values)==0,'singular shift reports fallback status')
  print *,'Dense shifted LU actions, original eigenpairs and singular status: PASS'
end program
