! sklearn 1.6.1 _expected_mutual_info_fast.pyx (BSD-3-Clause).
! Positive-integer lgam branches from SciPy 1.15.3 xsf/cephes/gamma.h (BSD).
! Cephes Copyright 1984, 1987, 1989, 1992 Stephen L. Moshier.
! Full retained terms: LICENSES/scipy-cephes-gamma-BSD.
! No general gamma API is exposed. Native caching/runtime adapters are MIT.
module sklearn_expected_information
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::iso_c_binding,only:c_double
 implicit none
 private
 public::expected_information_counts
 interface
  pure function source_log(x)bind(c,name='fsklearn_emi_log')result(y)
   import c_double
   real(c_double),value::x
   real(c_double)::y
  end function
  pure function source_exp(x)bind(c,name='fsklearn_emi_exp')result(y)
   import c_double
   real(c_double),value::x
   real(c_double)::y
  end function
  pure function source_lgamma(x)bind(c,name='fsklearn_emi_lgamma')result(y)
   import c_double
   real(c_double),value::x
   real(c_double)::y
  end function
 end interface
contains
 real(dp)function scipy_log_factorial(n)result(value)
  integer,intent(in)::n
  real(dp),parameter::coefficients(5)=[8.11614167470508450300e-4_dp,-5.95061904284301438324e-4_dp, &
   7.93650340457716943945e-4_dp,-2.77777777730099687205e-3_dp,8.33333333333331927722e-2_dp]
  real(dp),parameter::ls2pi=0.91893853320467274178_dp
  real(dp)::x,z,p,q,u
  integer::i
  x=real(n,dp)+1
  if(x<13)then
   z=1;p=0;u=x
   do while(u>=3)
    p=p-1;u=x+p;z=z*u
   end do
   do while(u<2)
    z=z/u;p=p+1;u=x+p
   end do
   value=source_log(z)
  else
   q=(x-.5_dp)*source_log(x)-x+ls2pi
   if(x>=1000)then
    if(x>1.e8_dp)then
     value=q;return
    end if
    p=1._dp/(x*x)
    p=((7.9365079365079365079365e-4_dp*p-2.7777777777777777777778e-3_dp)*p+.0833333333333333333333_dp)/x
   else
    z=1._dp/(x*x);p=coefficients(1)
    do i=2,5
     p=p*z+coefficients(i)
    end do
    p=p/x
   end if
   value=q+p
  end if
 end function
 real(dp)function expected_information_counts(a,b,n)result(value)
  integer(int64),intent(in)::a(:),b(:)
  integer,intent(in)::n
  real(dp),allocatable::factorial(:),denominator(:),log_a(:),log_b(:),log_nk(:),fraction(:),gln_nk(:)
  real(dp)::logn,g,term
  integer::i,j,k,ai,bj,first,last,maximum,ierr
  value=0
  if(n==0.or.size(a)==1.or.size(b)==1)return
  call require(n<huge(n),'expected MI sample count exceeds native index range')
  maximum=int(max(maxval(a),maxval(b)))
  allocate(factorial(0:n),denominator(0:n),log_a(size(a)),log_b(size(b)), &
   log_nk(maximum),fraction(maximum),gln_nk(maximum),stat=ierr)
  call require(ierr==0,'expected MI workspace allocation failed')
  do i=0,n
   factorial(i)=scipy_log_factorial(i);denominator(i)=source_lgamma(real(i,dp)+1)
  end do
  logn=source_log(real(n,dp))
  do i=1,size(a)
   log_a(i)=0
   if(a(i)>0)log_a(i)=source_log(real(a(i),dp))
  end do
  do j=1,size(b)
   log_b(j)=0
   if(b(j)>0)log_b(j)=source_log(real(b(j),dp))
  end do
  do k=1,maximum
   log_nk(k)=logn+source_log(real(k,dp));fraction(k)=real(k,dp)/real(n,dp)
   gln_nk(k)=factorial(k)+factorial(n)
  end do
  do i=1,size(a)
   ai=int(a(i));if(ai==0)cycle
   do j=1,size(b)
    bj=int(b(j));if(bj==0)cycle
    first=max(1,ai-n+bj);last=min(ai,bj)
    do k=first,last
     term=log_nk(k)-log_a(i)-log_b(j)
     g=factorial(ai)+factorial(bj)+factorial(n-ai)+factorial(n-bj)-gln_nk(k) &
      -denominator(ai-k)-denominator(bj-k)-denominator(n-ai-bj+k)
     value=value+(fraction(k)*term)*source_exp(g)
    end do
   end do
  end do
 end function
end module
