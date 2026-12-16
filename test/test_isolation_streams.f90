program test_isolation_streams
 use sklearn_common,only:dp,require
 use sklearn_isolation_forest,only:isolation_forest
 use sklearn_legacy_rng,only:legacy_random_state
 implicit none
 type(isolation_forest)::m
 type(legacy_random_state)::r,s
 real(dp)::x(31,3),weights(31),discard,left,right
 real(dp),allocatable::before(:)
 integer,allocatable::labels(:)
 integer::i,j,seed
 do i=1,31
  x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(i,dp)]
 end do
 weights=1;call r%seed(42);discard=r%normal();s=r
 m%random_state=-1;m%n_estimators=3
 call m%fit(x,random_state=r)
 do i=1,31
  discard=s%uniform()
 end do
 do i=1,3
  seed=s%integer_index(2147483647)
 end do
 left=r%normal();right=s%normal();call require(left==right,'shared isolation targets and forest seed stream')
 before=m%score_samples(x);m%warm_start=.true.
 call m%fit(x,weights(:0),random_state=r)
 do i=1,31
  discard=s%uniform()
 end do
 left=r%normal();right=s%normal();call require(left==right,'no-growth fit consumes targets only, ignoring unused weights')
 call require(all(before==m%score_samples(x)),'no-growth fit retains all trees')
 m%n_estimators=5;labels=m%fit_predict(x,random_state=r)
 do i=1,31
  discard=s%uniform()
 end do
 do i=1,5
  seed=s%integer_index(2147483647)
 end do
 left=r%normal();right=s%normal();call require(left==right,'growing warm fit skips old seed count before new seeds')
 call require(all(labels==m%predict(x)),'borrowed isolation fit_predict')
 print *,'IsolationForest borrowed streams: PASS'
end program
