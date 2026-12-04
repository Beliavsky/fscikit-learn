program reference_knn_callback_driver
 use sklearn_common,only:dp,require
 use sklearn_knn_impute,only:knn_imputer,missing_indicator
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(knn_imputer)::model
 type(missing_indicator)::indicator
 real(dp),allocatable::x(:,:),q(:,:),original_x(:,:),original_q(:,:),z(:,:)
 real(dp)::marker,memory
 integer::n,p,m,neighbors,metric,weights,keep,add,operation,input,output,i,j,metric_calls,weight_calls
 integer,allocatable::weight_shapes(:,:)
 character(1024)::path
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after_flags(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
 read(input,*)n,p,m,neighbors,metric,weights,keep,add,operation
 read(input,*)marker,memory
 allocate(x(n,p),q(m,p),weight_shapes(max(1,(m+n)*p),2));metric_calls=0;weight_calls=0
 do i=1,n
  read(input,*)x(i,:)
 end do
 do i=1,m
  read(input,*)q(i,:)
 end do
 close(input);original_x=x;original_q=q
 model%n_neighbors=neighbors;model%missing_values=marker
 model%keep_empty_features=keep/=0;model%add_indicator=add/=0
 if(metric/=0)then
  model%metric='callable';model%metric_function=>distance
 end if
 if(weights==1)model%weights='distance'
 if(weights>=2)then
  model%weights='callable';model%weights_function=>weight
 end if
 if(metric==-1)model%metric='invalid'
 if(weights==-1)model%weights='invalid'
 if(metric==-2)nullify(model%metric_function)
 if(weights==-2)then
  model%weights='callable';nullify(model%weights_function)
 end if
 call ieee_set_flag(ieee_all,.false.)
 call ieee_set_flag(ieee_inexact,mod(abs(metric),2)==0)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 select case(operation)
 case(1);z=model%fit_transform(x,memory)
 case(3)
  indicator%missing_values=marker;indicator%error_on_new=add/=0
  if(keep/=0)indicator%features='all'
  call indicator%fit(x);z=merge(1._dp,0._dp,indicator%transform(q))
 case default
  call model%fit(x);z=model%transform(q,memory)
 end select
 call ieee_get_flag(ieee_all,after_flags);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after_flags).and.all(modes.eqv.after_modes),'KNN imputer changed IEEE state')
 call require(all(transfer(x,[0_int64],size(x))==transfer(original_x,[0_int64],size(x))), &
  'KNN imputer changed training input')
 call require(all(transfer(q,[0_int64],size(q))==transfer(original_q,[0_int64],size(q))), &
  'KNN imputer changed query input')
 call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
 write(output,*)shape(z)
 write(output,'(*(es26.17e3,1x))')reshape(z,[size(z)])
 if(operation==3)then
  write(output,*)indicator%features_
 else
  write(output,*)merge(1,0,model%valid_mask_)
  write(output,*)model%indicator_%features_
 end if
 write(output,*)metric_calls,weight_calls
 write(output,*)reshape(transpose(weight_shapes(:weight_calls,:)),[2*weight_calls])
 close(output)
contains
 function distance(a,b,missing_values)result(value)
  real(dp),intent(in)::a(:),b(:),missing_values
  real(dp)::value,total
  logical::valid(size(a))
  integer::k,count_
  metric_calls=metric_calls+1
  if(ieee_is_nan(missing_values))then
   valid=.not.ieee_is_nan(a).and..not.ieee_is_nan(b)
  else
   valid=a/=missing_values.and.b/=missing_values
  end if
  total=0;count_=count(valid)
  do k=1,size(a)
   if(valid(k))total=total+abs(a(k)-b(k))
  end do
  value=ieee_value(0._dp,ieee_quiet_nan)
  if(count_>0)value=total*size(a)/count_
  select case(metric)
  case(2);value=ieee_value(0._dp,ieee_quiet_nan)
  case(3);value=ieee_value(0._dp,ieee_positive_inf)
  case(4);value=-value
  case(5);value=0
  case(6);if(count_>0)value=value+sum(pack(a,valid))*.1_dp
  case(7);value=-0._dp
  case(8)
   if(b(1)==0)value=ieee_value(0._dp,ieee_positive_inf)
  end select
 end function
 function weight(d)result(w)
  real(dp),intent(in)::d(:,:)
  real(dp),allocatable::w(:,:)
  integer::r,c
  weight_calls=weight_calls+1;weight_shapes(weight_calls,:)=shape(d)
  w=1._dp/(1+abs(d))
  select case(weights)
  case(3);w=0
  case(4)
   do c=1,size(d,2)
    w(:,c)=real(2*mod(c,2)-1,dp)
   end do
  case(5);w=ieee_value(0._dp,ieee_quiet_nan)
  case(6);w(:,1)=ieee_value(0._dp,ieee_positive_inf)
  case(7)
   do r=1,size(d,1)
    do c=1,size(d,2)
     w(r,c)=r+c
    end do
   end do
  case(8);w=-0._dp
  case(9);w=ieee_value(0._dp,ieee_positive_inf)
  end select
 end function
end program
