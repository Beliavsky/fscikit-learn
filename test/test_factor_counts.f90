program test_factor_counts
  use sklearn_common,only:dp,require
  use sklearn_factor_analysis,only:factor_analysis
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  type(factor_analysis)::base,large,zero,wide
  real(dp)::x(7,3),w(3,7),constant(1,4)
  logical::flags(size(ieee_all)),after(size(ieee_all)),halting(size(ieee_all)),after_halting(size(ieee_all))
  integer::i,j,method
  do j=1,3
    do i=1,7
      x(i,j)=sin(real(i*j,dp))+.2_dp*i*j
    end do
  end do
  w=transpose(x);constant=0
  do method=1,2
    base=factor_analysis();base%n_components=3;base%max_iter=1
    if(method==2)base%svd_method='randomized'
    large=base;large%n_components=6
    call base%fit(x);call large%fit(x)
    call require(large%n_components==6,'FA preserves oversized request')
    call require(all(shape(large%components_)==[3,3]),'FA uses thin factors')
    call require(maxval(abs(base%get_covariance()-large%get_covariance()))<1.e-10_dp,'FA oversized covariance')
    call require(abs(large%loglike_(1)-base%loglike_(1)+10.5_dp)<1.e-9_dp,'FA requested count in likelihood')
    wide=base;wide%n_components=-1;call wide%fit(w)
    call require(all(shape(wide%components_)==[3,7]),'FA default wide fit')
    zero=base;zero%n_components=0;call zero%fit(w)
    call require(all(shape(zero%components_)==[0,7]),'FA empty factors')
    zero=base;zero%n_components=8;zero%max_iter=4;zero%tol=0
    call ieee_set_flag(ieee_all,.false.)
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,halting)
    call zero%fit(constant)
    call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_halting)
    call require(all(flags.eqv.after).and.all(halting.eqv.after_halting),'FA fit preserves IEEE state')
    call require(all(.not.ieee_is_finite(zero%loglike_)).and.all(zero%loglike_>0),'FA zero singular positive infinity')
    call require(zero%n_iter_==4.and..not.zero%converged_,'FA infinite history keeps iterating')
    call require(all(shape(zero%components_)==[1,4]),'FA one-sample thin fit')
  end do
  print *,'factor counts native passed'
end program
