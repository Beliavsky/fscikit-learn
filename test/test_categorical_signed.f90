program test_categorical_signed
  use sklearn_categorical_nb,only:categorical_nb
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite,ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(categorical_nb)::model
  real(dp)::x(4,1),pair(2,1),single(1,1)
  real(dp),allocatable::probability(:,:),wide(:,:),weights(:)
  integer,allocatable::labels(:)
  integer::i
  character(32)::mode
  call get_command_argument(1,mode)
  x(:,1)=[0._dp,1._dp,0._dp,1._dp];pair(:,1)=[0._dp,1._dp];single=0
  select case(trim(mode))
  case('nan_weight');call model%fit(x,[-2,-2,7,7],[ieee_value(0._dp,ieee_quiet_nan),1._dp,1._dp,1._dp])
  case('inf_weight');call model%fit(x,[-2,-2,7,7],[ieee_value(0._dp,ieee_positive_inf),1._dp,1._dp,1._dp])
  case('negative_range');call model%fit(single,[-2],[-huge(1._dp)])
  case('memory')
    allocate(wide(256,1),weights(256),labels(256))
    do i=1,256
      wide(i,1)=merge(0._dp,499999._dp,mod(i,2)==1)
      weights(i)=merge(1._dp,-.5_dp,mod(i,2)==1);labels(i)=merge(-2,7,mod(i,2)==1)
    end do
    call model%fit(wide,labels,weights)
    call model%partial_fit(wide,labels,sample_weight=-weights)
    call require(all(model%class_count_==0).and.all(model%category_count_(1)%values==0),'wide category cancellation')
    call model%partial_fit(wide,labels,sample_weight=.5_dp*weights)
    probability=model%predict_proba(wide)
    call require(all(model%class_count_==[64._dp,-32._dp]).and.size(model%category_count_(1)%values,2)==500000, &
      'wide signed category counts')
    print *,'Wide signed CategoricalNB: PASS';stop
  end select
  call require(len_trim(mode)==0,'signed CategoricalNB guard unexpectedly accepted')
  call model%fit(x,[-2,-2,7,7],[1._dp,-.5_dp,1._dp,-.5_dp])
  call require(all(model%class_count_==.5_dp),'signed categorical class counts')
  call require(all(model%category_count_(1)%values(1,:)==[1._dp,-.5_dp]),'signed category bins')
  call require(maxval(abs(model%feature_log_prob_(1)%values(1,:)-log([2._dp,.5_dp]/2.5_dp)))<1.e-14_dp, &
    'signed categorical smoothing')
  call model%partial_fit(pair,[-2,-2],sample_weight=[-1._dp,.5_dp])
  call require(model%class_count_(1)==0.and.all(model%category_count_(1)%values(1,:)==0),'categorical retraction')
  model%alpha=0;model%fit_prior=.false.;call model%fit(pair,[-2,-2],[1._dp,-1._dp])
  call require(.not.ieee_is_finite(model%feature_log_prob_(1)%values(1,1)).and. &
    model%feature_log_prob_(1)%values(1,1)>0,'categorical zero-total positive infinity')
  probability=model%predict_proba(pair)
  call require(all(ieee_is_nan(probability)),'categorical infinite/undefined normalization')
  model%alpha=1;call model%fit(single,[-2],[1.e16_dp])
  pair=0;call model%partial_fit(pair,[-2,-2],sample_weight=[-1.e16_dp,1._dp])
  call require(model%class_count_(1)==0.and.model%category_count_(1)%values(1,1)==0,'categorical batch count order')
  print *,'Signed CategoricalNB counts, retraction, batch order and IEEE likelihoods: PASS'
end program
