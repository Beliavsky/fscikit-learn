program test_knn_callbacks
 use sklearn_common,only:dp,require
 use sklearn_knn_impute,only:knn_imputer,missing_indicator
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(knn_imputer)::model,copy
 type(missing_indicator)::indicator
 real(dp)::x(4,3),q(2,3)
 real(dp),allocatable::z(:,:),again(:,:),large(:,:)
 logical,allocatable::mask(:,:)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 integer::i,calls,expected_rows
 character(32)::mode
 call get_command_argument(1,mode)
 do i=1,4
  x(i,:)=[real(2*i-2,dp),real(10*i,dp),-9._dp]
 end do
 q(1,:)=[1._dp,-9._dp,-9._dp];q(2,:)=[5._dp,-9._dp,7._dp]
 model%missing_values=-9;model%n_neighbors=2
 model%metric='callable';model%metric_function=>distance
 model%weights='callable';model%weights_function=>weight
 expected_rows=2;calls=0
 select case(trim(mode))
 case('metric_missing');nullify(model%metric_function)
 case('weight_missing');nullify(model%weights_function)
 end select
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 call model%fit(x)
 select case(trim(mode))
 case('metric_cleared');nullify(model%metric_function)
 case('weight_cleared');nullify(model%weights_function)
 case('memory_negative');z=model%transform(q,-1._dp);error stop 'negative memory accepted'
 case('memory_nan');z=model%transform(q,ieee_value(0._dp,ieee_quiet_nan));error stop 'NaN memory accepted'
 end select
 z=model%transform(q)
 call require(size(z,2)==2.and.all(abs(z(:,2)-[15._dp,35._dp])<1.e-13_dp),'custom metric and matrix weights')
 call require(calls==1,'weights see the complete receiver batch for one feature')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'callback imputer preserves IEEE flags and modes')
 calls=0;expected_rows=1;again=model%transform(q,working_memory=0._dp)
 call require(all(again==z).and.calls==2,'zero memory uses one-row chunks')
 copy=model;x(:,2)=100
 call model%fit(x);again=copy%transform(q,0._dp)
 call require(all(again==z),'model assignment owns training data and retains procedures')
 copy%weights_function=>zero_weights;again=copy%transform(q)
 call require(all(again(:,2)==0),'masked zero-weight average retains zero numerator')
 copy%weights='uniform';copy%metric='nan_euclidean';copy%keep_empty_features=.true.;copy%add_indicator=.true.
 again=copy%transform(q)
 call require(size(again,2)==4.and.all(again(:,3)==0).and.all(again(:,4)==[1._dp,0._dp]), &
  'numeric missing marker and original empty-feature indicators')
 indicator%missing_values=-9;mask=indicator%fit_transform(q)
 call require(all(indicator%features_==[2,3]).and.all(mask(:,1)),'numeric standalone missing indicator')
 call require(all(q(:,2)==-9).and.q(2,3)==7,'query ownership')
 if(mode=='--memory')then
  allocate(large(1000000,2));large(:,1)=1;large(:,2)=-9
  model=knn_imputer();model%missing_values=-9
  call model%fit(large);z=model%transform(large,working_memory=0._dp)
  call require(all(shape(z)==[1000000,1]).and.all(z==1),'complete valid features bypass pairwise distances')
  print *,'Million-row imputer fast path, eight-terabyte distance grid avoided: PASS'
 end if
 print *,'KNN custom metrics/weights, numeric markers, chunking, copy and IEEE state: PASS'
contains
 function distance(a,b,missing_values)result(value)
  real(dp),intent(in)::a(:),b(:),missing_values
  real(dp)::value
  integer::j
  value=0
  do j=1,size(a)
   if(a(j)==missing_values.or.b(j)==missing_values)cycle
   value=value+abs(a(j)-b(j))
  end do
 end function
 function weight(d)result(w)
  real(dp),intent(in)::d(:,:)
  real(dp),allocatable::w(:,:)
  calls=calls+1
  call require(size(d,1)==expected_rows.and.size(d,2)==2,'matrix callback batch dimensions')
  w=1._dp/(1+d)
  if(mode=='weight_shape')w=w(:,:1)
 end function
 function zero_weights(d)result(w)
  real(dp),intent(in)::d(:,:)
  real(dp),allocatable::w(:,:)
  w=d;w=0
 end function
end program
