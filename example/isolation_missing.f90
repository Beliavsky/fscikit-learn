program isolation_missing
 use sklearn,only:dp,isolation_forest
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(isolation_forest)::model
 real(dp)::x(6,3),query(1,3),scores(1),nan
 integer::i
 nan=ieee_value(0._dp,ieee_quiet_nan)
 do i=1,6;x(i,:)=real(i-1,dp);end do
 x(1,:)=nan;query=nan;model%n_estimators=3;model%random_state=7
 call model%fit(x);scores=model%score_samples(query)
 print '(a,f6.3)','Missing IsolationForest score: ',scores(1)
end program
