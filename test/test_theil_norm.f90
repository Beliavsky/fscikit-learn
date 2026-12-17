program test_theil_norm
 use sklearn_common,only:dp,require
 implicit none
 interface
 function fsk_svd_theil_dnrm2(n,x,incx)result(value)
 import dp
 integer,intent(in)::n,incx
 real(dp),intent(in)::x(*)
 real(dp)::value
 end function
 end interface
 real(dp)::x(20),stride(4)
 x=[ &
  -1.24620838145765278e+00_dp, &
  -1.03379904666677058e+00_dp, &
  9.33804036463723591e-02_dp, &
  -7.74264804684366759e-01_dp, &
  -6.97130045658794772e-01_dp, &
  1.23095154018428654e+00_dp, &
  9.73791214884881740e-01_dp, &
  -1.09379420429478302e+00_dp, &
  -2.54252724318663859e-01_dp, &
  -8.71605722456185950e-01_dp, &
  5.16187029638659589e-01_dp, &
  -1.19191064269799329e+00_dp, &
  1.28959926208597175e+00_dp, &
  5.57309502146638547e-01_dp, &
  1.64293919176798808e-01_dp, &
  -1.97376712471530186e-01_dp, &
  3.23992726643744833e+00_dp, &
  2.59829447535537827e-01_dp, &
  3.82525120084667547e-01_dp, &
  8.39657958491642820e-01_dp]
 call require(fsk_svd_theil_dnrm2(20,x,1)==4.83145019333244896e+00_dp, &
  'OpenBLAS extended norm fixture at the GELSS rank threshold')
 stride=[3._dp,99._dp,4._dp,99._dp]
 call require(fsk_svd_theil_dnrm2(2,stride,2)==5._dp,'strided extended norm')
 call require(fsk_svd_theil_dnrm2(0,stride,1)==0.and.fsk_svd_theil_dnrm2(2,stride,0)==0,'empty/zero-stride norm')
 stride(1)=3.e300_dp;stride(3)=4.e300_dp
 call require(abs(fsk_svd_theil_dnrm2(2,stride,2)/5.e300_dp-1)<1.e-15_dp,'extended norm avoids squared overflow')
 stride(1)=3.e-300_dp;stride(3)=4.e-300_dp
 call require(abs(fsk_svd_theil_dnrm2(2,stride,2)/5.e-300_dp-1)<1.e-15_dp,'extended norm avoids squared underflow')
 print *,'TheilSen private OpenBLAS norm fixtures and range checks PASS'
end program
