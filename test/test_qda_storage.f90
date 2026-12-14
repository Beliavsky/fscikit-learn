program test_qda_storage
  use sklearn_common,only:dp,require
  use sklearn_discriminant_analysis,only:quadratic_discriminant_analysis,linear_discriminant_analysis
  use,intrinsic::ieee_exceptions
  implicit none
  type(quadratic_discriminant_analysis)::model,stored
  type(linear_discriminant_analysis)::linear
  real(dp)::x(18,5),wide(6,11)
  real(dp),allocatable::before(:,:),after(:,:),rotation(:,:),identity(:,:),expected(:,:)
  integer::y(18),i,j,c
  logical::flags(size(ieee_all)),modes(size(ieee_all)),now_flags(size(ieee_all)),now_modes(size(ieee_all))
  do i=1,18
    y(i)=10*(1+mod(i,3))
    do j=1,5
      x(i,j)=sin(real(i*j,dp)*.17_dp)+cos(real(i+j,dp)*.31_dp)+.2_dp*y(i)
    end do
  end do
  model%reg_param=.2_dp
  call ieee_set_flag(ieee_inexact,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call model%fit(x,y)
  call ieee_get_flag(ieee_all,now_flags);call ieee_get_halting_mode(ieee_all,now_modes)
  call require(all(flags.eqv.now_flags).and.all(modes.eqv.now_modes),'QDA economy fit preserves IEEE state')
  call require(.not.allocated(model%covariance_).and..not.allocated(model%precision_),'QDA default avoids square diagnostics')
  before=model%decision_function(x)
  call check_state('QDA decision preserves existing IEEE flags')
  before=model%predict_log_proba(x)
  call check_state('QDA log probability preserves existing IEEE flags')
  before=model%predict_proba(x)
  call check_state('QDA probability preserves existing IEEE flags')
  before=model%predict_proba(x);stored=model;stored%store_covariance=.true.;call stored%fit(x,y)
  after=stored%predict_proba(x)
  call require(all(before==after),'covariance storage does not change QDA predictions')
  call require(all(shape(stored%covariance_)==[5,5,3]),'explicit covariance storage')
  do c=1,3
    rotation=stored%subspaces_(c)%rotations
    expected=matmul(rotation*spread(stored%subspaces_(c)%scalings,1,5),transpose(rotation))
    call require(maxval(abs(stored%covariance_(:,:,c)-expected))<1.e-11_dp,'stored covariance from thin class factors')
  end do
  do j=1,11
    do i=1,6
      wide(i,j)=sin(real(i*j,dp)*.21_dp)+.3_dp*i
    end do
  end do
  stored%store_covariance=.false.;call stored%fit(wide,[1,1,1,2,2,2])
  call require(.not.allocated(stored%covariance_).and..not.allocated(stored%precision_),'refit clears previously stored square diagnostics')
  do c=1,2
    rotation=stored%subspaces_(c)%rotations
    call require(all(shape(rotation)==[11,3]),'wide QDA uses min(class samples,features) directions')
    identity=matmul(transpose(rotation),rotation)
    do i=1,3
      identity(i,i)=identity(i,i)-1
    end do
    call require(maxval(abs(identity))<1.e-12_dp,'LAPACK completes thin zero axes orthogonally')
  end do
  linear%store_covariance=.true.;call linear%fit(x,y)
  call require(allocated(linear%covariance_),'inherited LDA covariance control remains available')
  linear%store_covariance=.false.;call linear%fit(x,y)
  call require(.not.allocated(linear%covariance_),'LDA refit clears optional covariance')
  print '(a)','QDA optional covariance, thin LAPACK factors, refits and LDA inheritance: PASS'
contains
  subroutine check_state(message)
    character(*),intent(in)::message
    call ieee_get_flag(ieee_all,now_flags);call ieee_get_halting_mode(ieee_all,now_modes)
    call require(all(flags.eqv.now_flags).and.all(modes.eqv.now_modes),message)
  end subroutine
end program
