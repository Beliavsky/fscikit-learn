program test_sparse_moments
  use sklearn_sparse_moments,only:mean_variance_axis,incr_mean_variance_axis
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
  use,intrinsic::ieee_exceptions
  implicit none
  type(csr_matrix)::x
  real(dp),allocatable::m(:),v(:),n(:),lm(:),lv(:)
  real(dp)::nan,ln(3),old_n(3)
  type(ieee_status_type)::status
  logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
  x=csr_from_arrays(4,3,[1,4,5,5,5],[1,2,3,3],[8._dp,1._dp,2._dp,5._dp])
  call mean_variance_axis(x,0,m,v,sum_weights=n)
  call require(all(m==[2._dp,.25_dp,1.75_dp]).and.all(v==[12._dp,.1875_dp,4.1875_dp]),'column moments')
  call require(all(n==4),'column counts')
  call mean_variance_axis(x,1,m,v)
  call require(abs(m(1)-11._dp/3)<1.e-15_dp.and.all(m(3:)==0),'row moments and omitted counts')
  lm=[2._dp,.25_dp,1.75_dp];lv=[12._dp,.1875_dp,4.1875_dp];ln=4;old_n=ln
  call incr_mean_variance_axis(x,0,lm,lv,ln,m,v,n)
  call require(all(m==[2._dp,.25_dp,1.75_dp]).and.all(n==8),'incremental duplicate batch')
  call require(all(lm==[8._dp,1._dp,7._dp]).and.all(lv==[48._dp,.75_dp,16.75_dp]),'Source mutates old statistics')
  call require(all(ln==old_n),'count input remains unchanged')
  lm=0;lv=0;call incr_mean_variance_axis(x,0,lm,lv,0,m,v,n,weights=.1_dp)
  call require(all(n==.4_dp).and.all(lm==0).and.all(lv==0),'scalar weights first pass')
  lm=0;lv=0;call incr_mean_variance_axis(x,0,lm,lv,0,m,v,n,weights=-.1_dp)
  call require(all(n==-.4_dp),'fractional negative total truncates to unsigned zero')
  nan=ieee_value(0._dp,ieee_quiet_nan)
  x=csr_from_arrays(2,2,[1,4,5],[1,1,2,2],[2._dp,-1._dp,nan,4._dp])
  call mean_variance_axis(x,0,m,v,sum_weights=n)
  call require(all(n==[2._dp,1._dp]).and.all(m==[.5_dp,4._dp]),'stored duplicate and missing-entry contract')
  call require(x%nnz()==4.and.all(x%indices==[1,1,2,2]),'CSR input is not canonicalized')
  call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  call mean_variance_axis(x,0,m,v,weights=[0._dp,0._dp],sum_weights=n)
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'complete IEEE state restored')
  call require(all(ieee_is_nan(m)).and.all(ieee_is_nan(v)).and.all(n==0),'zero weights quiet NaNs')
  call ieee_set_status(status)
  print *,'sparse moments axes, weights, NaNs, raw storage, online mutation and IEEE: PASS'
end program
