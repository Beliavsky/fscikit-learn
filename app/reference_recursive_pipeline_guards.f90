program reference_recursive_pipeline_guards
 use sklearn,only:dp,pipeline,rfe,rfecv,ridge,decision_tree_classifier,standard_scaler,csr_from_dense,kfold
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(pipeline)::prototype
 type(ridge)::base
 type(decision_tree_classifier)::tree
 type(standard_scaler)::scale
 type(kfold)::splitter
 class(rfe),allocatable::model
 real(dp)::x(24,4),y(24),w(24),value
 real(dp),allocatable::z(:,:)
 character(32)::mode
 integer::i,j
 do i=1,24
 do j=1,4;x(i,j)=sin(real(i*j,dp)*.71_dp)+cos(real(i+j,dp)*.3_dp);enddo
 y(i)=2*x(i,1)-x(i,3)
 enddo
 w=1;scale%with_mean=.false.;base%solver='lsqr';base%tol=1.e-12_dp;tree%max_depth=3
 call get_command_argument(1,mode)
 if(trim(mode)=='unknown_score')then
  allocate(rfecv::model)
  select type(model)
  type is(rfecv);splitter%n_splits=3;model%cv_splits=splitter%split(24);model%scoring='missing_score'
  end select
 else
  allocate(rfe::model);model%n_features_to_select=2
 endif
 if(trim(mode)=='center')scale%with_mean=.true.
 allocate(prototype%steps(2));prototype%steps(1)%name='scale';allocate(prototype%steps(1)%model,source=scale)
 prototype%steps(2)%name='reg'
 if(trim(mode)=='no_decision')then
  y=merge(1._dp,0._dp,y>0);allocate(prototype%steps(2)%model,source=tree)
  model%importance_getter='named_steps.reg.feature_importances_'
 else
  allocate(prototype%steps(2)%model,source=base);model%importance_getter='named_steps.reg.coef_'
 endif
 select case(trim(mode))
 case('invalid_step');model%step=0
 case('auto');model%importance_getter='auto'
 case('unknown');model%importance_getter='named_steps.missing.coef_'
 case('attribute');model%importance_getter='named_steps.reg.feature_importances_'
 end select
 if(trim(mode)=='center')then
  call model%fit(csr_from_dense(x),y,prototype)
 else if(trim(mode)=='weights')then
  call model%fit(x,y,prototype,sample_weight=[1._dp])
 else
  call model%fit(x,y,prototype,sample_weight=w)
 endif
 select case(trim(mode))
 case('no_decision');z=model%decision_function(x)
 case('nan');x(1,1)=ieee_value(0._dp,ieee_quiet_nan);z=model%transform(x)
 end select
 print *,'unexpected guard acceptance'
end program
