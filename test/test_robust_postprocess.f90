program test_robust_postprocess
 use sklearn_robust_covariance,only:min_cov_det,elliptic_envelope
 use sklearn_common,only:dp,require
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(min_cov_det)::model
 type(elliptic_envelope)::envelope
 real(dp)::x(3,1),ignored(0,1)
 real(dp),allocatable::corrected(:,:),again(:,:),location(:),covariance(:,:)
 logical,allocatable::support(:)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 character(32)::argument
 call get_command_argument(1,argument)
 if(trim(argument)=='--memory')then
  call memory_probe()
  stop
 end if
 if(len_trim(argument)>0)then
  select case(trim(argument))
  case('unfitted_correct')
   corrected=model%correct_covariance(ignored)
  case('unfitted_reweight')
   call model%reweight_covariance(x)
  case('length')
   model%dist_=[1._dp];call model%reweight_covariance(x)
  case('empty')
   model%dist_=[100._dp,100._dp,100._dp];call model%reweight_covariance(x)
  case('zero_raw')
   model%raw_covariance_=reshape([0._dp],[1,1]);model%dist_=[1._dp,2._dp,3._dp]
   model%support_=[.true.,.false.,.false.];corrected=model%correct_covariance(ignored)
  case('selected_nan')
   x=ieee_value(0._dp,ieee_quiet_nan);model%dist_=[0._dp,0._dp,0._dp]
   call model%reweight_covariance(x)
  case default
   error stop 'unknown guard'
  end select
  error stop 'guard accepted invalid state'
 end if
 x(:,1)=[0._dp,1._dp,2._dp]
 model%raw_covariance_=reshape([1._dp],[1,1]);model%raw_location_=[0._dp]
 model%raw_support_=[.true.,.true.,.true.];model%support_=model%raw_support_
 model%dist_=[1._dp,2._dp,3._dp];model%covariance_=reshape([7._dp],[1,1])
 model%precision_=reshape([1._dp/7],[1,1]);model%location_=[4._dp];model%n_features_in_=1
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 corrected=model%correct_covariance(ignored)
 call require(corrected(1,1)>4,'correction uses current distances')
 call require(model%covariance_(1,1)==7.and.model%location_(1)==4,'correction leaves fitted covariance/location unchanged')
 again=model%correct_covariance(ignored)
 call require(abs(again(1,1)-1)<1.e-12_dp,'repeated correction uses normalized current distances')
 call model%reweight_covariance(x,location,covariance,support)
 call require(location(1)==1.and.abs(covariance(1,1)-2._dp/3)<1.e-14_dp,'reweight returns empirical moments')
 call require(all(support).and.all(model%support_.eqv.support),'reweight returns and retains support')
 call require(maxval(abs(model%dist_-[1.5_dp,0._dp,1.5_dp]))<1.e-14_dp,'reweight replaces distances')
 model%store_precision=.false.;call model%reweight_covariance(x)
 call require(.not.allocated(model%precision_),'reweight clears disabled precision cache')
 envelope%dist_=[1._dp,2._dp,3._dp];envelope%offset_=17;envelope%assume_centered=.true.
 call envelope%reweight_covariance(x,location,covariance,support)
 call require(location(1)==0.and.abs(covariance(1,1)-5._dp/3)<1.e-14_dp,'inherited centered reweight')
 call require(envelope%offset_==17,'standalone reweight preserves envelope offset')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'robust postprocessing preserves IEEE state')
 location=99;covariance=99;support=.false.
 call require(envelope%location_(1)==0.and.all(envelope%support_),'returned arrays own their storage')
 call model%fit(x)
 corrected=model%correct_covariance(x)
 call model%reweight_covariance(x,location,covariance,support)
 call require(location(1)==1.and.all(support),'public methods work after ordinary fitting')
 call ieee_set_flag(ieee_all,.false.)
 call model%fit(x)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(.not.any(after).and.all(modes.eqv.after_modes),'MCD fit preserves initially clear IEEE flags')
 call envelope%fit(x)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(.not.any(after).and.all(modes.eqv.after_modes),'envelope fit preserves initially clear IEEE flags')
 print *,'Robust correction returns, state mutations, repeated calls, reweight/cache and envelope inheritance: PASS'
contains
 subroutine memory_probe()
  type(min_cov_det)::large
  real(dp),allocatable::data(:,:),estimate(:,:),center(:)
  logical,allocatable::selected(:)
  integer::i
  allocate(data(1000000,1),large%dist_(1000000),large%support_(1000000))
  do i=1,size(data,1)
   data(i,1)=mod(i,7)
  end do
  large%raw_covariance_=reshape([1._dp],[1,1]);large%dist_=1;large%support_=.true.
  estimate=large%correct_covariance(data)
  call large%reweight_covariance(data,center,estimate,selected)
  call require(all(selected),'million-row support')
  write(*,*)'location',center
  write(*,*)'covariance',estimate
  write(*,*)'distance_sum',sum(large%dist_)
  print *,'Million-row robust postprocessing workspace: PASS'
 end subroutine
end program
