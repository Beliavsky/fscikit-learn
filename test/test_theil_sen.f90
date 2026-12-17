program test_theil_sen
  use sklearn
  use sklearn_common, only: require
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(theil_sen_regressor) :: robust,repeat,capped,scalar,wide,cancellation
  type(linear_regression) :: ols
  real(dp) :: x(30,2),y(30),clean(30),sx(6,1),sy(6),wx(2,3),wy(2)
  type(legacy_random_state)::state,control
  integer,allocatable::intrinsic_seed(:)
  real(dp)::expected_random,actual_random
  real(dp)::cancel_x(12,2),cancel_expected(12)
  integer :: i,j,k,seed_size
  character(32)::mode
  call get_command_argument(1,mode)
  do i=1,30
    x(i,1)=real(i,dp)/10; x(i,2)=2*x(i,1)
  end do
  clean=2*x(:,1)+0.5_dp; y=clean; y(:4)=y(:4)+20
  robust%tol=1.e-9_dp; robust%max_iter=2000
  call robust%fit(x(:,1:1),y); call ols%fit(x(:,1:1),y)
  call require(robust%converged_.and.robust%exhaustive_,'exhaustive robust convergence')
  call require(robust%n_subsamples_==2.and.robust%n_subpopulation_==435,'subset count and resolved size')
  call require(all(robust%subsets_(1,:)==[1,2]).and.all(robust%subsets_(435,:)==[29,30]), &
    'lexicographic subset enumeration')
  call require(abs(robust%coef_(1)-2)<1.e-6_dp.and.abs(robust%intercept_-0.5_dp)<1.e-6_dp, &
    'TheilSen recovers contaminated line')
  call require(sum((robust%predict(x(:,1:1))-clean)**2)<sum((ols%predict(x(:,1:1))-clean)**2)*1.e-8_dp, &
    'TheilSen improves contaminated least squares')
  call require(robust%breakdown_>0.28_dp.and.robust%breakdown_<0.3_dp,'pairwise breakdown estimate')
  robust%n_subsamples=30; call robust%fit(x(:,1:1),y)
  call require(robust%n_subpopulation_==1,'full subset population')
  call require(abs(robust%breakdown_-(1-0.5_dp**(1._dp/30))/30)<1.e-15_dp, &
    'finite-sample approximate breakdown')
  call require(abs(robust%coef_(1)-ols%coef_(1))<1.e-10_dp,'full subset equals least squares')
  robust%n_subsamples=0; robust%max_subpopulation=17; robust%random_state=19
  if(mode=='negative_seed')then
    robust%random_state=-1;call robust%fit(x(:,1:1),y)
  end if
  call random_seed(size=seed_size);allocate(intrinsic_seed(seed_size));intrinsic_seed=17
  call random_seed(put=intrinsic_seed);call random_number(expected_random)
  call random_seed(put=intrinsic_seed)
  call robust%fit(x(:,1:1),y);call random_number(actual_random)
  call require(expected_random==actual_random,'TheilSen must not consume intrinsic global RNG')
  call require(all(robust%subsets_(1,:)==[14,4]).and.all(robust%subsets_(2,:)==[17,20]).and. &
    all(robust%subsets_(3,:)==[6,27]),'NumPy seeded choice without replacement')
  call require(robust%n_features_in_==1.and.robust%n_targets_==1,'TheilSen fitted feature/target metadata')
  repeat=robust; call repeat%fit(x(:,1:1),y)
  call require(.not.robust%exhaustive_.and.robust%n_subpopulation_==17,'sampled subset cap')
  call require(all(robust%subsets_==repeat%subsets_).and.all(robust%coef_==repeat%coef_), &
    'sampled subset reproducibility')
  do i=1,robust%n_subpopulation_
    call require(all(robust%subsets_(i,:)>=1).and.all(robust%subsets_(i,:)<=30),'valid subset indices')
    do j=1,robust%n_subsamples_
      do k=j+1,robust%n_subsamples_
        call require(robust%subsets_(i,j)/=robust%subsets_(i,k),'sampling without replacement within subset')
      end do
    end do
  end do
  call state%seed(19);control=state
  call robust%fit(x(:,1:1),y,random_state=state)
  call require(all(robust%subsets_==repeat%subsets_),'external stream first fit equals scalar seed')
  call robust%fit(x(:,1:1),y,random_state=state)
  call require(any(robust%subsets_/=repeat%subsets_),'shared stream advances across sampled fits')
  robust%n_subsamples=30;control=state
  call robust%fit(x(:,1:1),y,random_state=state)
  call require(state%raw_uint32()==control%raw_uint32(),'exhaustive fit consumes no stream draws')
  robust%n_subsamples=0;robust%random_state=-99
  call robust%fit(x(:,1:1),y,random_state=state)
  robust%random_state=19
  capped%max_iter=1; capped%tol=1.e-14_dp; call capped%fit(x(:,1:1),y)
  call require(.not.capped%converged_.and.capped%n_iter_==0,'capped spatial median status and index')
  do i=1,6
    sx(i,1)=i; sy(i)=real(i*i,dp)
  end do
  scalar%fit_intercept=.false.; call scalar%fit(sx,sy)
  call require(scalar%coef_(1)==3.5_dp.and.scalar%intercept_==0,'scalar coefficient median')
  call require(scalar%n_iter_==1.and.scalar%converged_,'scalar median shortcut')
  robust%max_subpopulation=10000; call robust%fit(x,3*x(:,1)+0.5_dp)
  call require(maxval(abs(robust%coef_-[0.6_dp,1.2_dp]))<1.e-8_dp,'rank-deficient minimum-norm subsets')
  wx=0; wx(1,1)=1; wx(2,2)=1; wy=[2._dp,4._dp]
  wide%fit_intercept=.false.; call wide%fit(wx,wy)
  call require(all(abs(wide%coef_-[2._dp,4._dp,0._dp])<1.e-12_dp),'underdetermined minimum-norm fit')
  call require(wide%n_subsamples_==2.and.wide%n_subpopulation_==1,'underdetermined uses all rows')
  ! NumPy 2.2.6 C-order matvec fixture: large opposing coefficients.
  cancel_x(:,1)=[ &
    7.59432784937312366e-01_dp, &
    -6.44990239634064988e-01_dp, &
    2.91255519999129575e-01_dp, &
    6.38298797129070894e-01_dp, &
    5.31229542523262266e-01_dp, &
    -1.25173295405182294e+00_dp, &
    2.01940321402350353e-01_dp, &
    6.75565065288118327e-01_dp, &
    -2.67101893673785395e-01_dp, &
    -1.49152789169954891e-01_dp, &
    -2.56972357824168496e-01_dp, &
    -1.31687341089948906e+00_dp]
  cancel_x(:,2)=cancel_x(:,1)
  cancellation%coef_=[ &
    -2.59997307478813789e+13_dp, &
    2.59997307478865039e+13_dp]
  cancel_expected=[ &
    3.89191696694703104e+00_dp, &
    -3.30608753157285973e+00_dp, &
    1.49289288926473462e+00_dp, &
    3.27088342361320672e+00_dp, &
    2.72177755414695000e+00_dp, &
    -6.41413498948976546e+00_dp, &
    1.03490233462620784e+00_dp, &
    3.46207751035878397e+00_dp, &
    -1.36936356411333593e+00_dp, &
    -7.64455968390123752e-01_dp, &
    -1.31708191400990970e+00_dp, &
    -6.74989249467344532e+00_dp]
  call require(maxval(abs(cancellation%predict(cancel_x)-cancel_expected))<1.e-14_dp, &
    'TheilSen preserves NumPy cancellation in dense prediction')
  print *, 'TheilSenRegressor tests passed'
end program
