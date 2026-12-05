program test_logistic_sag_state
  use sklearn_common,only:dp,require
  use sklearn_logistic_sag,only:logistic_sag_solve,logistic_sag_state
  use sklearn_legacy_rng,only:legacy_random_state
  use,intrinsic::ieee_exceptions
  implicit none
  type(logistic_sag_state)::memory,empty
  type(legacy_random_state)::rng
  real(dp)::x(43,3),point(1,4),weight(43),before(1,4)
  integer::y(43),i,iterations
  logical::ok,halting(5),after(5),raised(5),flags_after(5)
  type(ieee_flag_type)::flags(5)=[ieee_invalid,ieee_divide_by_zero,ieee_overflow,ieee_underflow,ieee_inexact]
  do i=1,43
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,5),dp)/5]
    y(i)=mod(i,2);weight(i)=.2_dp+real(mod(i,7),dp)/5
  end do
  call rng%seed(17);point=0
  call ieee_get_halting_mode(flags,halting);call ieee_get_flag(flags,raised)
  call logistic_sag_solve(point,y,weight,1._dp,.3_dp,0._dp,3,.true.,rng,memory,iterations,ok,dense=x)
  call ieee_get_halting_mode(flags,after);call ieee_get_flag(flags,flags_after)
  call require(all(halting.eqv.after).and.all(raised.eqv.flags_after),'SAGA preserves all IEEE modes and flags')
  call require(maxval(abs(memory%sum_gradient-matmul(memory%gradient_memory,x)))<1.e-12_dp,'gradient memory reconstructs feature sums')
  call require(maxval(abs(memory%intercept_sum_gradient-sum(memory%gradient_memory,dim=2)))<1.e-12_dp,'gradient memory reconstructs intercept sums')
  call require(memory%num_seen==count(memory%seen/=0),'distinct seen row accounting')
  before=point
  call logistic_sag_solve(point,y,weight,2._dp,0._dp,0._dp,0,.false.,rng,empty,iterations,ok,dense=x)
  call require(iterations==1.and.ok.and.all(point==before),'Source zero-epoch accounting preserves coefficients')
  call require(empty%num_seen==0.and.all(empty%seen==0).and.all(empty%gradient_memory==0),'zero epochs initializes empty gradient history')
  print *,'SAG/SAGA independent memory sums, IEEE preservation and zero epochs: PASS'
end program
