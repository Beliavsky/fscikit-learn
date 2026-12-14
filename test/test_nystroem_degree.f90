program test_nystroem_degree
  use sklearn,only:dp,nystroem,csr_matrix
  use sklearn_sparse,only:csr_from_dense
  use sklearn_common,only:require
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  use,intrinsic::ieee_exceptions,only:ieee_invalid,ieee_get_flag
  implicit none
  type(nystroem)::model
  type(csr_matrix)::sparse
  real(dp)::x(1,2),query(1,2),expected
  real(dp),allocatable::z(:,:),other(:,:)
  logical::before,after
  x(1,:)=[1._dp,2._dp];sparse=csr_from_dense(x)
  model%kernel='poly';model%degree=1.5_dp;model%gamma=.5_dp;model%coef0=1;model%n_components=1
  z=model%fit_transform(x)
  expected=sqrt(3.5_dp*sqrt(3.5_dp))
  call require(abs(z(1,1)-expected)<1.e-13_dp,'fractional degree does not truncate to integer')
  other=model%transform(sparse)
  call require(abs(other(1,1)-expected)<1.e-13_dp,'fractional mixed sparse query')
  z=model%fit_transform(sparse)
  call require(abs(z(1,1)-expected)<1.e-13_dp,'fractional sparse fit')
  model%degree=2.5_dp
  z=model%transform(x)
  expected=(3.5_dp**2*sqrt(3.5_dp))/expected
  call require(abs(z(1,1)-expected)<1.e-12_dp,'query uses live real degree with fitted normalization')
  query=-10
  call ieee_get_flag(ieee_invalid,before)
  z=model%transform(query)
  call ieee_get_flag(ieee_invalid,after)
  call require(ieee_is_nan(z(1,1)),'negative base and fractional exponent returns Source NaN')
  call require(before.eqv.after,'fractional domain result preserves invalid flag')
  model%degree=0;z=model%transform(x)
  call require(abs(z(1,1)-1/sqrt(3.5_dp*sqrt(3.5_dp)))<1.e-13_dp,'Source query skips estimator degree bounds')
  model%kernel='polynomial';model%degree=2
  z=model%fit_transform(x)
  call require(abs(z(1,1)-3.5_dp)<1.e-13_dp,'integer assignment remains supported')
  print *,'Nystroem real degree, dense/CSR/mixed, live control, NaN and IEEE state: PASS'
end program
