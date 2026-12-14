program test_ridge_cv_svd_ieee
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use,intrinsic::ieee_exceptions
  implicit none
  type(ridge_cv)::model
  real(dp)::x(9,1),y(9),w(9)
  logical::before(5),after(5),halt_before(5),halt_after(5)
  integer::i,k
  do i=1,9
    x(i,1)=real(i,dp);y(i)=real(mod(i,3),dp);w(i)=real(2+mod(i,3),dp)
  end do
  model%alphas=[.1_dp,1._dp,10._dp];model%gcv_mode='svd';model%store_cv_results=.true.
  do k=0,1
    model%fit_intercept=k==1
    ! Irrational square-root weights must not leak an inexact flag from
    ! preprocessing, even when the caller starts with every flag clear.
    call ieee_set_flag(ieee_all,.false.)
    call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,halt_before)
    call model%fit(x,y,w)
    call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,halt_after)
    call require(all(before.eqv.after),'dense SVD RidgeCV restores initially clear IEEE flags')
    call require(all(halt_before.eqv.halt_after),'dense SVD RidgeCV restores halting modes')
  end do
  print *,'Dense SVD RidgeCV complete IEEE preservation including preprocessing: PASS'
end program
