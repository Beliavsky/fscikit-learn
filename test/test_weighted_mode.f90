program test_weighted_mode
  use sklearn_extmath,only:weighted_mode,weighted_mode_result
  use sklearn_common,only:dp,require
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
  implicit none
  type(weighted_mode_result)::result,copy
  real(dp)::a(2,3),w(2,3),nan,inf
  nan=ieee_value(0._dp,ieee_quiet_nan);inf=ieee_value(0._dp,ieee_positive_inf)
  result=weighted_mode([4,1,4,2,4,2],[1._dp,3._dp,.5_dp,1.5_dp,1._dp,2._dp])
  call require(result%values(1,1)==2.and.result%counts(1,1)==3.5_dp,'source weighted mode example')
  result=weighted_mode([1,2,1],reshape([1,3,1],[1,3]))
  call require(result%values(1,1)==2.and.result%counts(1,1)==3,'leading singleton weight dimension')
  a(1,:)=[1,2,1];a(2,:)=[2,2,3];w=1
  result=weighted_mode(a,w,axis=0)
  call require(all(result%values(1,:)==[1,2,1]),'weighted mode sorted tie handling')
  copy=result;result%values=99;call require(copy%values(1,1)==1,'mode results own storage')
  result=weighted_mode(a,[1,2,3],axis=1)
  call require(all(result%values(:,1)==[1,2]),'weight vector broadcasts over columns')
  result=weighted_mode(a,w,flatten=.true.)
  call require(result%values(1,1)==2.and.result%counts(1,1)==3,'C-order flattened reduction')
  result=weighted_mode([9007199254740992_int64,9007199254740993_int64],[1,2])
  call require(result%counts(1,1)==2,'int64 classes remain distinct above exact real64 range')
  result=weighted_mode([7,7],[-1,-2]);call require(result%values(1,1)==0,'nonpositive bins retain source zero mode')
  result=weighted_mode([nan,nan],nan)
  call require(result%values(1,1)==0.and.result%counts(1,1)==0,'NaN labels never match bins')
  result=weighted_mode([1,2],[1._dp,nan])
  call require(result%values(1,1)==1.and.ieee_is_nan(result%counts(1,1)),'NaN counts retain prior mode')
  result=weighted_mode([1,1],[inf,-inf])
  call require(ieee_is_nan(result%counts(1,1)),'quiet invalid weighted sum')
  print *,'weighted_mode numeric ranks, broadcasting, exact int64 grouping and IEEE cases: PASS'
end program
