program reference_ransac_forests_guards
 use sklearn,only:dp,ransac_regressor,random_forest_regressor,extra_trees_regressor,csr_from_dense,csc_from_csr
 use sklearn_csc,only:csc_matrix
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(ransac_regressor)::model
 type(random_forest_regressor)::tree
 type(extra_trees_regressor)::extra
 type(csc_matrix)::query
 real(dp)::x(25,3),fit_x(25,3),q(25,3),y(25),bad_weights(2),nan
 real(dp),allocatable::values(:)
 integer::i,j,kind
 character(64)::arg,mode
 call get_command_argument(1,arg);read(arg,*)kind;call get_command_argument(2,mode)
 do j=1,3
 do i=1,25
 x(i,j)=sin(.31_dp*i*j)
 end do
 end do
 y=.7_dp*x(:,1)-.2_dp*x(:,3)+.5_dp;fit_x=x;q=x;bad_weights=1
 nan=ieee_value(0._dp,ieee_quiet_nan)
 if(trim(mode)=='dense_nan_fit')fit_x(4,2)=nan
 if(trim(mode)=='dense_nan_query'.or.trim(mode)=='csr_nan_query')q(4,2)=nan
 tree%n_estimators=3;extra%n_estimators=3;tree%random_state=73;extra%random_state=73
 if(trim(mode)=='bad_seed_override')then
 tree%random_state=-1;extra%random_state=-1
 endif
 if(kind==0)then
 allocate(model%base_estimator,source=tree)
 else
 allocate(model%base_estimator,source=extra)
 endif
 if(trim(mode)/='missing_min')call model%set_min_samples(8)
 model%residual_threshold=10;model%max_trials=1;model%random_state=0
 if(trim(mode)=='outer_bad_seed')model%random_state=-1
 if(trim(mode)=='weight_length')then
 call model%fit(fit_x,y,bad_weights)
 else if(trim(mode)=='query_nan_tail')then
 call model%fit(csr_from_dense(fit_x),y)
 else
 call model%fit(fit_x,y)
 endif
 select case(trim(mode))
 case('query_width');values=model%predict(q(:,:2))
 case('csr_nan_query');values=model%predict(csr_from_dense(q))
 case('query_nan_tail')
 query=csc_from_csr(csr_from_dense(q));query%data=[query%data,nan];query%indices=[query%indices,1]
 values=model%predict(query)
 case default;values=model%predict(q)
 end select
 print '(*(ES25.16E3,1X))',values
end program
