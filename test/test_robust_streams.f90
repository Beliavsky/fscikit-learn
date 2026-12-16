program test_robust_streams
  use sklearn_common,only:dp,require
  use sklearn_robust_covariance,only:fast_mcd,min_cov_det,elliptic_envelope
  use sklearn_legacy_rng,only:legacy_random_state
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  use,intrinsic::ieee_exceptions
  implicit none
  type(min_cov_det)::model
  type(elliptic_envelope)::envelope
  type(legacy_random_state)::r,s
  real(dp)::x(35,2),warm,left,right,query(1,2)
  real(dp),allocatable::values_query(:)
  logical::before_flags(size(ieee_all)),before_modes(size(ieee_all)),after_flags(size(ieee_all)),after_modes(size(ieee_all))
  real(dp),allocatable::location(:),covariance(:,:),dist(:)
  logical,allocatable::support(:)
  integer,allocatable::labels(:)
  integer::i
  do i=1,35
    x(i,1)=sin(real(i,dp))+.01_dp*i;x(i,2)=cos(real(2*i,dp))
  end do
  call r%seed(42);warm=r%normal();s=r
  call fast_mcd(x,location,covariance,support,dist,random_state=r)
  model%random_state=-1;call model%fit(x,random_state=s)
  call require(all(model%raw_support_.eqv.support),'FastMCD and MinCovDet share initialization stream')
  left=r%normal();right=s%normal();call require(left==right,'robust stream tails')
  s=r;call fast_mcd(x(:,1:1),location,covariance,support,dist,random_state=r)
  left=r%normal();right=s%normal();call require(left==right,'univariate FastMCD consumes no RNG draws')
  envelope%random_state=-1;labels=envelope%fit_predict(x,random_state=r)
  call require(size(labels)==35,'EllipticEnvelope borrowed fit_predict')
  model%location_=[.1_dp,-.2_dp];model%covariance_=reshape([1._dp,0._dp,0._dp,1._dp],[2,2])
  model%precision_=reshape([1.2_dp,.3_dp,.3_dp,.7_dp],[2,2]);query(1,:)=[.7_dp,.9_dp]
  values_query=model%mahalanobis(query)
  call require(values_query(1)==1.675_dp,'robust query follows scipy cdist then square (Source scalar fixture)')
  model%precision_=reshape([-1._dp,0._dp,0._dp,-1._dp],[2,2])
  call ieee_get_flag(ieee_all,before_flags);call ieee_get_halting_mode(ieee_all,before_modes)
  values_query=model%mahalanobis(query)
  call ieee_get_flag(ieee_all,after_flags);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(all(ieee_is_nan(values_query)),'indefinite precision yields quiet NaN query distance')
  call require(all(before_flags.eqv.after_flags).and.all(before_modes.eqv.after_modes),'query preserves caller IEEE state')
  print *,'Robust covariance borrowed streams: PASS'
end program
