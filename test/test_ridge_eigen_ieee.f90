program test_ridge_eigen_ieee
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use,intrinsic::ieee_exceptions
  implicit none
  type(ridge_cv)::model
  type(csr_matrix)::sparse
  real(dp)::x(9,2),y(9),w(9)
  logical::before(5),after(5),halt_before(5),halt_after(5)
  integer::i,k,route
  do i=1,9
    x(i,:)=[real(i,dp),real(mod(i,2),dp)]
    y(i)=real(mod(i,3),dp);w(i)=real(2+mod(i,3),dp)
  end do
  sparse=csr_from_dense(x);model%alphas=[.1_dp,1._dp,10._dp];model%store_cv_results=.true.
  do route=1,3
    model%gcv_mode='eigen';if(route==3)model%gcv_mode='svd'
    do k=0,1
      model%fit_intercept=k==1
      call ieee_set_flag(ieee_all,.false.)
      call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,halt_before)
      if(route==1)then
        call model%fit(x,y,w)
      else
        call model%fit(sparse,y,w)
      end if
      call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,halt_after)
      call require(all(before.eqv.after),'Ridge eigen/covariance restores initially clear IEEE flags')
      call require(all(halt_before.eqv.halt_after),'Ridge eigen/covariance restores halting modes')
    end do
  end do
  print *,'Dense/CSR Gram and covariance RidgeCV complete IEEE preservation: PASS'
end program
