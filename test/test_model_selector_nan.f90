program test_model_selector_nan
 use sklearn,only:dp,select_from_model,decision_tree_regressor
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
 implicit none
 type(select_from_model)::selector
 type(decision_tree_regressor)::tree
 real(dp)::x(36,4),y(36)
 real(dp),allocatable::z(:,:)
 integer::i,j
 character(32)::mode
 do i=1,36
 do j=1,4;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
 enddo
 y=3*x(:,3)-2*x(:,4)
 do j=1,4
 do i=j+3,36,j+3;x(i,j)=ieee_value(0._dp,ieee_quiet_nan);enddo
 enddo
 tree%max_depth=4;tree%random_state=7
 call get_command_argument(1,mode)
 if(trim(mode)=='prefit')then
  call tree%fit(x,y);selector%prefit=.true.
 endif
 z=selector%fit_transform(x,y,tree)
 call require(any(ieee_is_nan(z)),'SelectFromModel must preserve allowed missing features')
 print *,'model selector missing-value contracts passed'
end program
