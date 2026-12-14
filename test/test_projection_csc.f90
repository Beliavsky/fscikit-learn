program test_projection_csc
  use sklearn_common,only:dp,require
  use sklearn_random_projection,only:gaussian_random_projection,sparse_random_projection
  use sklearn_csc,only:csc_matrix,csc_from_arrays,csc_from_dense,csr_from_csc
  use sklearn_sparse,only:csr_matrix
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_legacy_rng,only:legacy_random_state
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
  implicit none
  type(csc_matrix)::x
  type(csr_matrix)::rows,output
  type(gaussian_random_projection)::g,h
  type(sparse_random_projection)::s,t
  type(legacy_random_state)::a,b
  type(composition_matrix)::mixed
  real(dp)::values(7)
  real(dp),allocatable::z(:,:),want(:,:),inverse(:,:)
  values=[.25_dp,.75_dp,0._dp,2._dp,-1._dp,0._dp,ieee_value(0._dp,ieee_quiet_nan)]
  x=csc_from_arrays(3,2,[1,4,7],[3,3,1,2,1,1,1],values);rows=csr_from_csc(x)
  g%n_components=2;h%n_components=2;g%compute_inverse_components=.true.;h%compute_inverse_components=.true.
  call a%seed(42);call b%seed(42)
  z=g%fit_transform(x,a);want=h%fit_transform(rows,b)
  call require(all(z==want).and.a%raw_uint32()==b%raw_uint32(),'CSC Gaussian fit/output/state')
  inverse=g%inverse_transform(csc_from_dense(z));want=h%inverse_transform(z)
  call require(maxval(abs(inverse-want))<1.e-12_dp,'CSC Gaussian inverse')
  s%n_components=2;t%n_components=2;s%density=.5_dp;t%density=.5_dp
  s%store_sparse_components=.true.;t%store_sparse_components=.true.
  call a%seed(17);call b%seed(17)
  output=s%fit_transform_sparse(x,a);want=t%fit_transform(rows,b);z=output%to_dense()
  call require(all(z==want).and.a%raw_uint32()==b%raw_uint32(),'CSC sparse output/state')
  mixed=s%transform_mixed(x);z=mixed%to_dense()
  call require(mixed%is_sparse().and.all(z==want),'CSC mixed sparse output')
  call a%seed(42);mixed=s%fit_transform_mixed(x,a)
  call require(mixed%is_sparse(),'CSC mixed fitting')
  call require(all(x%indices==[3,3,1,2,1,1,1]).and.all(x%indptr==[1,4,7]),'CSC input indices preserved')
  call require(all(x%data(:6)==values(:6)).and.ieee_is_nan(x%data(7)),'CSC active and inactive values preserved')
  print *,'Projection CSC fitting, transforms, inverses, sparse/mixed adapters and active prefix: PASS'
end program
