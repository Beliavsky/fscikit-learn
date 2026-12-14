program test_fourier_rng
  use sklearn,only:dp,rbf_sampler,skewed_chi2_sampler
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_common,only:require
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(rbf_sampler)::rbf
  type(skewed_chi2_sampler)::skewed
  type(legacy_random_state)::rng
  real(dp)::x(3,1),discard
  real(dp),allocatable::z(:,:),first(:,:)
  integer,allocatable::before(:),after(:)
  integer::n
  x(:,1)=[0._dp,1._dp,2._dp]
  call random_seed(size=n);allocate(before(n),after(n));call random_seed(get=before)
  call rng%seed(42);discard=rng%normal()
  rbf%n_components=2;rbf%gamma=.5_dp;rbf%random_state=-1
  call rbf%fit(x,random_state=rng)
  call require(all(rbf%random_weights_(1,:)==[-.13826430117118466_dp,.6476885381006925_dp]),'Source warmed RBF normals')
  skewed%n_components=3;skewed%random_state=-1
  z=skewed%fit_transform(x,random_state=rng)
  call require(maxval(abs(skewed%random_weights_(1,:)-[-.7612409092156703_dp,.49171395857435746_dp, &
    .10285978503949848_dp]))<1.e-12_dp,'Source skewed weights after RBF shared-stream fit')
  call require(maxval(abs(skewed%random_offset_-[4.448951217224888_dp,.12933619211510794_dp, &
    6.094123332392967_dp]))<1.e-12_dp,'Source shared-stream offsets')
  call require(rng%normal()==1.5230298564080254_dp,'uniform-only skewed fit preserves Gaussian cache')
  call require(rng%raw_uint32()==3575313899_int64,'Source continuation across both sampler types')
  rbf%random_state=4294967295_int64;rbf%n_components=1
  z=rbf%fit_transform(x)
  call require(rbf%random_weights_(1,1)==.6484086742306527_dp,'RBF maximum uint32 seed field')
  first=rbf%random_weights_;call rbf%fit(x)
  call require(all(rbf%random_weights_==first),'integer RBF seed restarts each fit')
  skewed%random_state=4294967295_int64
  call skewed%fit(x);first=skewed%random_weights_;call skewed%fit(x)
  call require(all(skewed%random_weights_==first),'integer skewed uint32 seed restarts each fit')
  call random_seed(get=after);call require(all(before==after),'Fourier samplers preserve intrinsic Fortran RNG')
  print *,'Fourier mutable RNG, shared sampler stream, cached normals and uint32 seeds: PASS'
end program
