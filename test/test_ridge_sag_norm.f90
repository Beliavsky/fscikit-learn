program test_ridge_sag_norm
  use sklearn,only:dp,ridge,csr_from_dense
  use sklearn_common,only:require
  implicit none
  type(ridge)::model
  ! Case 3425: storage-dependent row-norm rounding affects exact stopping.
  real(dp),parameter::x(1,9)=reshape([ &
    2.11062523522474965e+00_dp, 1.71233521975130021e+00_dp, 2.26353509039218181e+00_dp, &
    1.98502222670412420e+00_dp, 1.94454129093642192e+00_dp, 1.79572113667881750e+00_dp, &
    2.36676240160220885e+00_dp, 1.95364115537935934e+00_dp, 1.87150165335106777e+00_dp ],[1,9])
  real(dp),parameter::y(1)=[ &
    2.64786644951177053e+00_dp ]
  real(dp),parameter::dense_expected(9)=[ &
    1.52165842152190811e-01_dp, 1.23451063889401677e-01_dp, 1.63189901040809215e-01_dp, &
    1.43110474458572334e-01_dp, 1.40191995337126146e-01_dp, 1.29462784047554930e-01_dp, &
    1.70632089488682859e-01_dp, 1.40848051425777582e-01_dp, 1.34926191736288087e-01_dp ]
  real(dp),parameter::sparse_expected(9)=[ &
    1.52165842152190867e-01_dp, 1.23451063889401427e-01_dp, 1.63189901040809243e-01_dp, &
    1.43110474458572334e-01_dp, 1.40191995337126146e-01_dp, 1.29462784047555068e-01_dp, &
    1.70632089488682442e-01_dp, 1.40848051425777637e-01_dp, 1.34926191736288198e-01_dp ]
  model%solver='saga';model%fit_intercept=.false.;model%alpha=.7_dp
  model%max_iter=25;model%tol=0;model%random_state=42
  call model%fit(x,y,sample_weight=2._dp)
  call require(model%n_iter_(1)==23.and.model%native_iterations_(1)==23,'dense Source SAGA epoch count uses einsum row norm')
  call require(model%converged_,'dense Source SAGA exact zero-change convergence')
  call require(maxval(abs(model%coef_-dense_expected))<1.e-13_dp,'dense single-sample SAGA Source coefficients')
  call model%fit(csr_from_dense(x),y,sample_weight=2._dp)
  call require(model%n_iter_(1)==25,'CSR retains its distinct Source row-norm epoch count')
  call require(maxval(abs(model%coef_-sparse_expected))<1.e-13_dp,'CSR single-sample SAGA Source coefficients')
  print *,'Dense Ridge SAG/SAGA uses Source row norms and preserves dense/CSR convergence epochs'
end program
