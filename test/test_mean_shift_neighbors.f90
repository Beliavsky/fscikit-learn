program test_mean_shift_neighbors
 use sklearn,only:dp,mean_shift,mean_shift_result
 use sklearn_common,only:require
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(mean_shift)::model,copy
 type(mean_shift_result)::functional
 real(dp)::x(120,2),seeds(2,2),q(2,2)
 integer,allocatable::labels(:),predicted(:)
 integer::i
 character(40)::guard
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 do i=1,size(x,1)
  x(i,:)=[real((i-1)/40,dp)*10,real(mod(i,5),dp)*.01_dp]
 end do
 seeds(1,:)=x(1,:);seeds(2,:)=x(41,:)
 call get_command_argument(1,guard)
 if(len_trim(guard)>0)then
  if(guard=='unfitted_predict')then
   predicted=model%predict(x)
  else if(guard=='seed_width')then
   call model%fit(x,seeds(:,1:1))
  else if(guard=='empty_seeds')then
   call model%fit(x,seeds(:0,:))
  else if(guard=='far_seeds')then
   seeds=99;model%bandwidth=.5_dp;call model%fit(x,seeds)
  else
   model%bandwidth=.5_dp;call model%fit(x)
   select case(trim(guard))
   case('predict_width');predicted=model%predict(x(:,1:1))
   case('empty_predict');predicted=model%predict(x(:0,:))
   case('nan_predict');q=0;q(1,1)=ieee_value(0._dp,ieee_quiet_nan);predicted=model%predict(q)
   end select
  end if
  error stop 'MeanShift guard did not reject input'
 end if
 model%bandwidth=.5_dp;model%cluster_all=.false.
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 labels=model%fit_predict(x,seeds)
 call require(model%n_features_in_==2.and.size(model%cluster_centers_,1)==2,'fitted feature width and two seeded modes')
 call require(all(labels(81:)==-1),'fit marks orphan training rows')
 q(1,:)=x(81,:);q(2,:)=x(1,:);predicted=model%predict(q)
 call require(all(predicted>=0),'predict assigns orphan queries to closest center')
 copy=model;call require(all(copy%predict(q)==predicted),'copied modes preserve predictions')
 functional=mean_shift(x,bandwidth=.5_dp,seeds=seeds,cluster_all=.false.)
 call require(all(functional%labels==labels),'functional result uses same seeded neighbor path')
 call model%fit(x(:,1:1))
 call require(model%n_features_in_==1.and.size(model%cluster_centers_,2)==1,'refit replaces feature width and centers')
 predicted=model%predict(x(:,1:1))
 call require(all(predicted>=0),'refitted model predicts through brute argmin path')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'MeanShift fit and predict preserve IEEE state')
 print *,'MeanShift neighbor modes, seeded fit_predict, orphan prediction, copy/refit and IEEE state: PASS'
end program
