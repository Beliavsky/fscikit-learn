program test_isolation_csr
  use sklearn_common,only:dp,require
  use sklearn_isolation_forest,only:isolation_forest
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_finite
  use,intrinsic::ieee_exceptions,only:ieee_invalid,ieee_overflow,ieee_get_flag,ieee_get_halting_mode
  implicit none
  type(isolation_forest)::model,trained,copy
  type(csr_matrix)::q,saved_query
  real(dp)::zero(1,2),one(1,2),left_score,right_score,denominator,nan,x(20,3),query(3,3)
  real(dp),allocatable::scores(:),baseline(:),wide_training(:,:)
  logical::flag_before(2),flag_after(2),halt_before,halt_after
  integer::i
  character(32)::action
  call get_command_argument(1,action)
  nan=ieee_value(0._dp,ieee_quiet_nan);zero=0;one=0;one(1,1)=1
  ! Independent three-node tree: unequal leaf masses make both paths observable.
  allocate(model%estimators_(1),model%estimators_features_(1))
  allocate(model%estimators_(1)%nodes_(3));model%estimators_(1)%node_count_=3
  model%n_features_in_=2;model%max_features_=2;model%max_samples_=4;model%n_estimators_=1
  model%estimators_(1)%n_features_in_=2;model%estimators_features_(1)%values=[1,2]
  model%estimators_(1)%nodes_(1)%feature=1;model%estimators_(1)%nodes_(1)%threshold=.5_dp
  model%estimators_(1)%nodes_(1)%left=2;model%estimators_(1)%nodes_(1)%right=3
  model%estimators_(1)%nodes_(1)%n_samples=4;model%estimators_(1)%nodes_(1)%missing_go_left=.true.
  model%estimators_(1)%nodes_(2)%depth=1;model%estimators_(1)%nodes_(2)%n_samples=3
  model%estimators_(1)%nodes_(3)%depth=1;model%estimators_(1)%nodes_(3)%n_samples=1
  q=csr_from_arrays(1,2,[1,1],[integer::],[real(dp)::])
  select case(trim(action))
  case('warm_features')
    block
      real(dp)::warm_x(6,3)
      do i=1,6;warm_x(i,:)=real(i-1,dp);end do
      trained%n_estimators=3;trained%random_state=7;trained%max_features=1
      call trained%fit(warm_x)
      trained%warm_start=.true.;trained%n_estimators=5;trained%max_features=0
      call trained%fit(warm_x);q=csr_from_dense(warm_x(:1,:));scores=trained%score_samples(q)
    end block
  case('unfitted');scores=trained%score_samples(q)
  case('width');q%n_cols=3;scores=model%score_samples(q)
  case('empty');q=csr_from_arrays(0,2,[1],[integer::],[real(dp)::]);scores=model%score_samples(q)
  case('pointer');q%indptr(2)=2;scores=model%score_samples(q)
  case('column');q=csr_from_arrays(1,2,[1,2],[1],[1._dp]);q%indices(1)=3;scores=model%score_samples(q)
  end select
  if(len_trim(action)>0.and.action/='memory')error stop 'CSR query guard was not raised'
  if(action=='memory')then
    allocate(wide_training(4,10000));wide_training=0
    wide_training(:,1)=[0._dp,1._dp,2._dp,3._dp]
    trained%n_estimators=2;trained%random_state=7;call trained%fit(wide_training)
    baseline=trained%score_samples(wide_training)
    q=csr_from_arrays(300000,10000,[(i,i=1,300001)],spread(1,1,300000), &
      [(real(mod(i-1,4),dp),i=1,300000)])
    scores=trained%score_samples(q)
    do i=1,size(scores)
      call require(scores(i)==baseline(1+mod(i-1,4)),'Large CSR query agrees with small dense reference')
    end do
    call require(all(ieee_is_finite(scores)),'Large CSR query scores are finite')
    print *, 'IsolationForest CSR memory: PASS';stop
  end if
  denominator=2*(log(3._dp)+.577215664901532860606512090082_dp)-1.5_dp
  left_score=-2._dp**(-(1+2*(log(2._dp)+.577215664901532860606512090082_dp)-4._dp/3)/denominator)
  right_score=-2._dp**(-1/denominator)
  scores=model%score_samples(q)
  call require(abs(scores(1)-left_score)<1.e-14_dp,'Implicit zero follows independently known left path')
  q=csr_from_arrays(1,2,[1,4],[1,1,1],[16777216._dp,1._dp,-16777216._dp])
  scores=model%score_samples(q)
  call require(abs(scores(1)-left_score)<1.e-14_dp,'CSR duplicates coalesce in float32, not real64')
  scores=model%score_samples(one)
  call require(abs(scores(1)-right_score)<1.e-14_dp,'Dense real64 sum then cast follows the distinct right path')
  zero(1,1)=nan;q=csr_from_arrays(1,2,[1,2],[1],[nan])
  scores=model%score_samples(q)
  call require(abs(scores(1)-right_score)<1.e-14_dp,'Sparse NaN ignores missing-left flag')
  scores=model%score_samples(zero)
  call require(abs(scores(1)-left_score)<1.e-14_dp,'Dense NaN follows missing-left flag')
  q=csr_from_arrays(1,2,[1,4],[1,1,1],[1.e40_dp,-1.e40_dp,1._dp])
  call ieee_get_flag(ieee_invalid,flag_before(1));call ieee_get_flag(ieee_overflow,flag_before(2))
  call ieee_get_halting_mode(ieee_invalid,halt_before)
  scores=model%score_samples(q)
  call ieee_get_flag(ieee_invalid,flag_after(1));call ieee_get_flag(ieee_overflow,flag_after(2))
  call ieee_get_halting_mode(ieee_invalid,halt_after)
  call require(all(flag_before.eqv.flag_after).and.(halt_before.eqv.halt_after),'Sparse casting/coalescing preserves IEEE state')
  call require(abs(scores(1)-right_score)<1.e-14_dp,'Overflowed duplicates become sparse NaN right path')
  do i=1,20
    x(i,1)=real(i-10,dp)/5;x(i,2)=sin(x(i,1));x(i,3)=cos(x(i,1))
  end do
  query=x([2,9,18],:);trained%n_estimators=5;trained%max_features=2;trained%random_state=17
  call trained%fit(x);q=csr_from_dense(query);saved_query=q;baseline=trained%score_samples(query)
  scores=trained%score_samples(q)
  call require(all(scores==baseline),'CSR selected-feature traversal matches dense query')
  call require(all(trained%predict(q)==trained%predict(query)),'CSR decisions and predictions match dense query')
  copy=trained
  call require(all(copy%score_samples(q)==baseline),'Copied forest retains CSR query behavior')
  call require(all(q%data==saved_query%data).and.all(q%indices==saved_query%indices).and. &
    all(q%indptr==saved_query%indptr),'CSR query leaves caller storage unchanged')
  print *, 'IsolationForest CSR casting, paths, IEEE state and feature subsets: PASS'
end program
