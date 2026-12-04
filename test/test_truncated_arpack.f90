program test_truncated_arpack
  use sklearn_common,only:dp,require
  use sklearn_decomposition,only:truncated_svd
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  type(truncated_svd)::model,dense,copied
  type(csr_matrix)::x,original
  real(dp)::values(96,32),constant(32,4)
  real(dp),allocatable::z(:,:),other(:,:),gram(:,:),residual(:,:),eye(:,:)
  logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
  integer::i,j,nseed
  integer,allocatable::before_seed(:),after_seed(:)
  do j=1,32
    do i=1,96
      values(i,j)=0
      if(mod(i+j,3)==0)values(i,j)=sin(.21_dp*i*j)+.03_dp*j
    end do
  end do
  x=csr_from_dense(values);original=x
  model%algorithm='arpack';model%n_components=3;model%random_state=7
  call random_seed(size=nseed);allocate(before_seed(nseed),after_seed(nseed));call random_seed(get=before_seed)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  z=model%fit_transform(x)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call random_seed(get=after_seed)
  call require(all(before_seed==after_seed),'ARPACK TruncatedSVD preserves global RNG')
  call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'ARPACK TruncatedSVD preserves IEEE state')
  call require(all(x%data==original%data).and.all(x%indices==original%indices).and. &
    all(x%indptr==original%indptr),'ARPACK TruncatedSVD preserves CSR storage')
  call require(model%n_components_==3.and.model%n_features_in_==32,'ARPACK TruncatedSVD dimensions')
  gram=matmul(transpose(values),values)
  residual=matmul(gram,transpose(model%components_))- &
    transpose(model%components_)*spread(model%singular_values_**2,1,32)
  call require(maxval(abs(residual))<1.e-10_dp,'ARPACK TruncatedSVD independent Gram residual')
  dense=model;other=dense%fit_transform(values)
  call require(maxval(abs(z-other))<1.e-9_dp,'dense/CSR ARPACK TruncatedSVD')
  copied=model;model%tol=.001_dp;z=model%fit_transform(x);other=model%transform(x)
  call require(all(z==other),'positive-tolerance fit-transform uses exact sparse projection')
  model%tol=0;constant=2;model%n_components=1;z=model%fit_transform(csr_from_dense(constant))
  call require(all(.not.ieee_is_finite(model%explained_variance_ratio_)), &
    'ARPACK constant-input variance ratio is undefined, not silently zero')
  other=copied%transform(x);call require(size(other,2)==3,'copied ARPACK TruncatedSVD owns state')
  print *,'Dense/CSR TruncatedSVD ARPACK contracts: PASS'
end program
