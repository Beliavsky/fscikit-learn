program reference_model_selector_guards
 use sklearn,only:dp,select_from_model,decision_tree_regressor,ridge,csr_from_dense
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan,ieee_positive_inf
 implicit none
 type(select_from_model)::selector
 type(decision_tree_regressor)::tree
 type(ridge)::linear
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
 select case(trim(mode))
 case('ridge_nan')
  call selector%fit(x,y,linear)
 case('tree_inf')
  x(1,1)=ieee_value(0._dp,ieee_positive_inf)
  call selector%fit(x,y,tree)
 case('sparse_nan')
  call selector%fit(csr_from_dense(x),y,tree)
 case('weights')
  call selector%fit(x,y,tree,sample_weight=[1._dp])
 case('inverse','criterion')
  call selector%fit(x,y,tree)
  if(trim(mode)=='inverse')then
   z=selector%transform(x);z=ieee_value(0._dp,ieee_quiet_nan)
   z=selector%inverse_transform(z)
  else
   select type(base=>selector%estimator)
   class is(decision_tree_regressor);base%criterion='absolute_error'
   end select
   z=selector%transform(x)
  endif
 end select
 print *,'guard unexpectedly accepted'
end program
