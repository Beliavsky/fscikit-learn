program test_bayesian_state
  use sklearn_common, only: dp,require
  use sklearn_bayesian_mixture, only: bayesian_gaussian_mixture
  use sklearn_legacy_rng, only: legacy_random_state
  use,intrinsic::ieee_exceptions
  implicit none
  type(bayesian_gaussian_mixture)::model,integer_model,copy
  type(legacy_random_state)::state,replay,before
  real(dp)::x(19,3),ignored
  real(dp),allocatable::a(:,:),b(:,:)
  integer,allocatable::la(:),lb(:),fit_labels(:),global_before(:),global_after(:)
  type(ieee_status_type)::saved
  logical::before_flags(size(ieee_all)),after_flags(size(ieee_all))
  integer::i,j,method
  character(20),parameter::inits(4)=[character(20)::'kmeans','random','random_from_data','k-means++']
  do i=1,size(x,1)
    x(i,:)=[sin(real(i,dp)),cos(2._dp*i),sin(.3_dp*i)]+merge(0._dp,4._dp,i<10)
  end do
  call random_seed(size=i);allocate(global_before(i),global_after(i));call random_seed(get=global_before)
  do method=1,4
    model=bayesian_gaussian_mixture(n_components=3,max_iter=4,n_init=3,random_state=17, &
      covariance_type='diag',init_params=inits(method))
    integer_model=model
    call state%seed(17);call model%fit(x,state);call integer_model%fit(x)
    call require(all(model%means_==integer_model%means_),'stream first fit equals integer fit')
    replay=state
    call model%sample(17,a,la,state)
    call integer_model%sample(17,b,lb,replay)
    call require(all(a==b).and.all(la==lb),'sampling consumes supplied stream')
    call same_state(state,replay)
    ! Odd normal priming retains a cached Gaussian across fit and sample.
    call state%seed(41);ignored=state%normal();replay=state
    copy=model
    fit_labels=model%fit_predict(x,state);call copy%fit(x,replay)
    call require(all(fit_labels==copy%predict(x)),'fit_predict stream forwarding')
    call same_state(state,replay)
    call model%sample(7,a,la,state);call copy%sample(7,b,lb,replay)
    call require(all(a==b).and.all(la==lb),'cached-normal sampling replay')
    call same_state(state,replay)
    call ieee_get_status(saved)
    call ieee_set_halting_mode(ieee_all,.false.)
    call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
    call ieee_get_flag(ieee_all,before_flags)
    call model%sample(x=a,labels=la,random_state_stream=state)
    call ieee_get_flag(ieee_all,after_flags)
    call require(size(a,1)==1.and.size(la)==1,'Bayesian default sample count')
    call require(all(before_flags.eqv.after_flags),'Bayesian sampling preserves IEEE flags')
    call ieee_set_status(saved)
    model%warm_start=.true.;before=state
    call model%fit(x,state)
    call same_state(state,before)
    do j=1,3
      call model%sample(1,a,la,state)
    end do
  end do
  call random_seed(get=global_after)
  call require(all(global_before==global_after),'mutable mixture leaves global RNG unchanged')
  print '(a)','Bayesian mixture mutable state native passed'
contains
  subroutine same_state(a,b)
    type(legacy_random_state),intent(in)::a,b
    type(legacy_random_state)::ra,rb
    real(dp)::va,vb
    integer::j
    ra=a;rb=b
    do j=1,5
      va=ra%normal();vb=rb%normal()
      call require(va==vb,'normal cache and stream agree')
    end do
    do j=1,630
      call require(ra%raw_uint32()==rb%raw_uint32(),'complete MT stream agrees')
    end do
  end subroutine
end program
