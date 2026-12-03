program forest_missing
 use sklearn,only:dp,random_forest_classifier
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(random_forest_classifier)::model
 real(dp)::x(6,1),query(1,1),nan
 integer::labels(6),predicted(1)
 nan=ieee_value(0._dp,ieee_quiet_nan)
 x(:,1)=[0._dp,1._dp,2._dp,3._dp,nan,nan];labels=[0,0,1,1,0,0]
 model%n_estimators=3;call model%set_bootstrap(.false.)
 call model%fit(x,labels)
 query=nan;predicted=model%predict(query)
 print '(a,i0)','Forest missing-value prediction: ',predicted(1)
end program
