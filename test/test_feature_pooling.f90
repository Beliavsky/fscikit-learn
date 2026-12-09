program test_feature_pooling
 use sklearn_cluster,only:feature_agglomeration
 use sklearn_common,only:dp,require
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(feature_agglomeration)::model,copy
 real(dp)::x(3,4),q(3,4)
 real(dp),allocatable::z(:,:),back(:,:),vector(:)
 integer::calls=0,i
 character(40)::guard
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 x(:,1)=[1._dp,2._dp,3._dp];x(:,2)=x(:,1)+.1_dp
 x(:,3)=[20._dp,30._dp,40._dp];x(:,4)=x(:,3)+.2_dp
 call get_command_argument(1,guard)
 if(len_trim(guard)>0)then
  select case(trim(guard))
  case('missing_fit')
   model%pooling_func='callable';call model%fit(x)
  case('unfitted_inverse')
   vector=model%inverse_transform([1._dp,2._dp])
  case('invalid_pool')
   model%pooling_func='unknown';call model%fit(x)
  case default
   call model%fit(x)
   select case(trim(guard))
   case('missing_transform');model%pooling_func='callable';z=model%transform(x)
   case('result_shape');model%pooling_func='callable';model%pooling_function=>bad_size;z=model%transform(x)
   case('inverse_width');vector=model%inverse_transform([1._dp])
   case('inverse_matrix_width');back=model%inverse_transform(reshape([1._dp],[1,1]))
   end select
  end select
  error stop 'feature pooling guard did not reject input'
 end if
 model%pooling_func='callable';model%pooling_function=>weighted
 call model%fit(x);call require(calls==0,'pooling callback is not called during fit')
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 z=model%transform(x);call require(calls==2,'one callback per feature group')
 call require(maxval(abs(z(:,1)-(x(:,3)+2*x(:,4))))<1.e-14_dp,'callable follows Source cluster order')
 call require(maxval(abs(z(:,2)-(x(:,1)+2*x(:,2))))<1.e-14_dp,'callable sees ascending feature order')
 vector=model%inverse_transform(z(1,:));back=model%inverse_transform(z)
 call require(all(vector==back(1,:)),'vector inverse matches row reconstruction')
 copy=model;call require(associated(copy%pooling_function),'model copy retains borrowed callback')
 z=copy%transform(x);call require(calls==4,'copied callback remains callable')
 model%pooling_function=>nonfinite;z=model%transform(x);back=model%inverse_transform(z)
 call require(all(ieee_is_nan(back(:,1:2))),'callback NaNs survive inverse reconstruction')
 call require(all(.not.ieee_is_finite(back(:,3:4))),'callback infinities survive inverse reconstruction')
 back=model%inverse_transform(reshape([real(dp)::],[0,2]))
 call require(all(shape(back)==[0,4]),'zero-row inverse accepts correct pooled width')
 model%pooling_func='mean';q=1.e308_dp;z=model%transform(q)
 call require(all(.not.ieee_is_finite(z)),'mean pooling retains Source overflow')
 model%pooling_func='median';z=model%transform(q)
 call require(all(.not.ieee_is_finite(z)),'even median retains Source sum overflow')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'feature pooling preserves IEEE state')
 q=-0._dp;z=model%transform(q)
 call require(all(sign(1._dp,z)>0),'median averaging starts from positive zero')
 model%pooling_func='max';z=model%transform(q)
 call require(all(sign(1._dp,z)<0),'maximum retains negative zero inputs')
 model%pooling_func='callable';model%pooling_function=>weighted;call model%fit(x)
 call require(associated(model%pooling_function),'refit retains callback association')
 print *,'Feature pooling callbacks, copy/refit lifecycle, inverse ranks, nonfinite outputs and IEEE state: PASS'
contains
 function bad_size(group)result(values)
  real(dp),intent(in)::group(:,:)
  real(dp),allocatable::values(:)
  allocate(values(max(0,size(group,1)-1)));values=0
 end function
 function weighted(group)result(values)
  real(dp),intent(in)::group(:,:)
  real(dp),allocatable::values(:)
  integer::j
  calls=calls+1;allocate(values(size(group,1)));values=0
  do j=1,size(group,2)
   values=values+real(j,dp)*group(:,j)
  end do
 end function
 function nonfinite(group)result(values)
  real(dp),intent(in)::group(:,:)
  real(dp),allocatable::values(:)
  allocate(values(size(group,1)))
  if(group(1,1)<10)then
   values=ieee_value(0._dp,ieee_quiet_nan)
  else
   values=ieee_value(0._dp,ieee_positive_inf)
  end if
 end function
end program
