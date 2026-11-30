program test_covariance_precision
 use sklearn_common,only:dp,require
 use sklearn_covariance,only:empirical_covariance,shrunk_covariance,ledoit_wolf,oas
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_negative
 use,intrinsic::ieee_exceptions,only:ieee_all,ieee_get_flag,ieee_get_halting_mode
 implicit none
 class(empirical_covariance),allocatable::model
 real(dp)::x(24,3),zero(24,3),value
 real(dp),allocatable::stored(:,:),lazy(:,:),copy(:,:),distances(:)
 logical::flags(size(ieee_all)),after_flags(size(ieee_all)),modes(size(ieee_all)),after_modes(size(ieee_all))
 character(30)::operation
 integer::i,kind
 do i=1,24
  x(i,:)=[sin(real(i,dp)),cos(real(i,dp)),real(i,dp)/10]
 end do
 call get_command_argument(1,operation)
 if(len_trim(operation)>0)then
  allocate(empirical_covariance::model)
  if(index(operation,'unfitted')==0)call model%fit(x)
  select case(trim(operation))
  case('get_unfitted');copy=model%get_precision()
  case('score_unfitted');value=model%score(x)
  case('distance_unfitted');distances=model%mahalanobis(x)
  case('score_width');value=model%score(x(:,:2))
  case('distance_width');distances=model%mahalanobis(x(:,:2))
  case('score_empty');value=model%score(x(:0,:))
  case('distance_empty');distances=model%mahalanobis(x(:0,:))
  case default;call require(.false.,'unknown precision test operation')
  end select
  call require(.false.,'invalid covariance operation unexpectedly accepted')
 end if
 do kind=1,4
  select case(kind)
  case(1);allocate(empirical_covariance::model)
  case(2);allocate(shrunk_covariance::model)
  case(3);allocate(ledoit_wolf::model)
  case(4);allocate(oas::model)
  end select
  call model%fit(x);stored=model%get_precision()
  call require(allocated(model%precision_),'default covariance precision is stored')
  copy=stored;copy(1,1)=copy(1,1)+1
  lazy=model%get_precision()
  call require(all(lazy==stored),'get_precision returns owned storage')
  value=model%score(x);distances=model%mahalanobis(x)
  model%store_precision=.false.;call model%fit(x)
  call require(.not.allocated(model%precision_),'refit clears previously stored precision')
  lazy=model%get_precision()
  call require(all(lazy==stored),'on-demand covariance precision reproduces stored precision')
  call require(.not.allocated(model%precision_),'get_precision does not populate disabled cache')
  call require(abs(model%score(x)-value)<1.e-13_dp,'lazy covariance scoring')
  call require(all(model%mahalanobis(x)==distances),'lazy covariance Mahalanobis distances')
  model%covariance_=2*model%covariance_;lazy=model%get_precision()
  call require(maxval(abs(lazy-stored/2))<1.e-12_dp,'lazy getter observes current covariance')
  model%store_precision=.true.;call model%fit(x)
  call require(allocated(model%precision_),'refit restores precision cache')
  model%store_precision=.false.;zero=0;call model%fit(zero)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  value=model%score(x)
  call ieee_get_flag(ieee_all,after_flags);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(.not.ieee_is_finite(value).and.ieee_is_negative(value),'singular covariance score is negative infinity')
  call require(all(flags.eqv.after_flags).and.all(modes.eqv.after_modes),'singular scoring preserves IEEE state')
  deallocate(model)
 end do
 print *,'stored and lazy covariance precision tests passed'
end program
