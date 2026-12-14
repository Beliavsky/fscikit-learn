program test_count_sketch_state
  use sklearn,only:dp,polynomial_count_sketch,csc_matrix,csc_from_dense
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_common,only:require
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
  implicit none
  type(polynomial_count_sketch)::model
  type(csc_matrix)::csc
  type(legacy_random_state)::rng
  real(dp)::x(2,2),discard
  real(dp),allocatable::z(:,:),dense(:,:)
  integer,allocatable::before(:),after(:)
  integer::n
  x(1,:)=[1._dp,0._dp];x(2,:)=[2._dp,3._dp];csc=csc_from_dense(x)
  csc%data=[csc%data,ieee_value(0._dp,ieee_quiet_nan)];csc%indices=[csc%indices,1]
  call random_seed(size=n);allocate(before(n),after(n));call random_seed(get=before)
  model%degree=2;model%n_components=5;model%coef0=.7_dp;model%random_state=-1
  call rng%seed(42);discard=rng%normal()
  call model%fit(csc,random_state=rng)
  call require(all(model%index_hash_==reshape([2,1,4,2,4,2],[2,3])),'Source warmed index hashes')
  call require(all(model%bit_hash_==reshape([-1,1,1,1,-1,1],[2,3])),'Source warmed bit hashes')
  model%degree=3;model%n_components=6
  z=model%fit_transform(csc,random_state=rng)
  call require(all(model%index_hash_==reshape([2,1,5,5,3,1,4,5,3],[3,3])),'Source continued index hashes')
  dense=model%transform(x)
  call require(maxval(abs(dense-z))<3.e-8_dp,'CSC active prefix matches dense transform')
  call require(size(csc%data)==4.and.ieee_is_nan(csc%data(4)),'CSC transform preserves inactive storage')
  call require(rng%normal()==-.13826430117118466_dp,'integer draws preserve Gaussian cache')
  call require(rng%raw_uint32()==2253890010_int64,'Source continued state after two hash fits')
  model%coef0=0;model%degree=2;model%n_components=1;model%random_state=4294967295_int64
  z=model%fit_transform(csc)
  call require(all(model%index_hash_==0),'single-bucket index hashes')
  call require(all(model%bit_hash_==reshape([1,-1,-1,1],[2,2])),'maximum uint32 seed bit hashes')
  call require(maxval(abs(z+1))<1.e-12_dp,'single-bucket signed polynomial sketch')
  call random_seed(get=after);call require(all(before==after),'CountSketch preserves intrinsic RNG')
  print *,'CountSketch CSC active-prefix, mutable hashes, cache, uint32 and one-bin sketches: PASS'
end program
