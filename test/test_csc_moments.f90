program test_csc_moments
  use sklearn_common,only:dp,require
  use sklearn_csc,only:csc_matrix,csc_from_arrays
  use sklearn_sparse_moments,only:mean_variance_axis,incr_mean_variance_axis
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
  use,intrinsic::ieee_exceptions
  implicit none
  type(csc_matrix)::x,original
  real(dp),allocatable::m(:),v(:),n(:),lm(:),lv(:)
  real(dp)::counts(3)
  integer::i
  type(ieee_status_type)::status
  logical::before_flags(size(ieee_all)),after_flags(size(ieee_all)),before_modes(size(ieee_all)),after_modes(size(ieee_all))
  x=csc_from_arrays(4,3,[1,2,3,5],[1,1,1,2],[8._dp,1._dp,2._dp,5._dp])
  call mean_variance_axis(x,0,m,v,sum_weights=n)
  call require(all(m==[2._dp,.25_dp,1.75_dp]).and.all(v==[12._dp,.1875_dp,4.1875_dp]),'CSC column moments')
  call require(all(n==4),'CSC column weight totals')
  lm=m;lv=v;counts=n
  call incr_mean_variance_axis(x,0,lm,lv,counts,m,v,n)
  call require(all(n==8).and.all(counts==4).and.all(m==[2._dp,.25_dp,1.75_dp]),'CSC online moments and unchanged counts')
  call require(all(lm==[8._dp,1._dp,7._dp]).and.all(lv==[48._dp,.75_dp,16.75_dp]),'CSC prior-state mutation')
  call mean_variance_axis(x,1,m,v)
  call require(abs(m(1)-11._dp/3)<1.e-15_dp.and.all(m(3:)==0),'CSC row moments')
  lm=0*m;lv=0*m
  call incr_mean_variance_axis(x,1,lm,lv,0,m,v,n,weights=.1_dp)
  call require(all(n==.30000000000000004_dp),'CSC scalar online weights')
  x=csc_from_arrays(2,2,[1,3,5],[1,1,1,2,1], &
    [2._dp,-1._dp,ieee_value(0._dp,ieee_quiet_nan),4._dp,99._dp]);original=x
  call mean_variance_axis(x,0,m,v,sum_weights=n)
  call require(all(m==[.5_dp,4._dp]).and.all(n==[2._dp,1._dp]),'CSC raw duplicate and missing-value moments')
  call require(all(x%indptr==original%indptr).and.all(x%indices==original%indices).and. &
    all(transfer(x%data,[0_int64])==transfer(original%data,[0_int64])),'CSC input and trailing capacity unchanged')
  call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  call ieee_set_halting_mode(ieee_invalid,.true.)
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,before_flags);call ieee_get_halting_mode(ieee_all,before_modes)
  call mean_variance_axis(x,0,m,v,weights=[0._dp,0._dp],sum_weights=n)
  call ieee_get_flag(ieee_all,after_flags);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(all(before_flags.eqv.after_flags).and.all(before_modes.eqv.after_modes),'CSC moments preserve caller IEEE state')
  call require(all(ieee_is_nan(m)).and.all(ieee_is_nan(v)).and.all(n==0),'CSC zero weights return quiet NaNs')
  call ieee_set_status(status)
  x%n_rows=100000;x%n_cols=200000
  deallocate(x%indptr,x%indices,x%data)
  allocate(x%indptr(200001),x%indices(100000),x%data(100000))
  x%indptr=100001;x%indptr(1)=1;x%indices=[(i,i=1,100000)];x%data=2
  call mean_variance_axis(x,0,m,v,sum_weights=n)
  call require(m(1)==2.and.all(m(2:)==0).and.all(v==0).and.all(n==100000),'large CSC column moments stay sparse')
  lm=0*m;lv=0*v
  call incr_mean_variance_axis(x,0,lm,lv,0,m,v,n,weights=.1_dp)
  call require(abs(m(1)-2)<1.e-10_dp.and.all(m(2:)==0).and.all(abs(n-10000)<1.e-9_dp),'large CSC scalar-weight online moments')
  call mean_variance_axis(x,1,m,v,sum_weights=n)
  call require(all(m==.00001_dp).and.all(n==200000),'large CSC row moments stay sparse')
  print *,'CSC moments batch/online, raw capacity, state mutation, IEEE and large sparse shape: PASS'
end program
