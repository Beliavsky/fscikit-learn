program test_nca_random_state
  use sklearn_common,only:dp,require
  use sklearn_nca,only:neighborhood_components_analysis
  use sklearn_decomposition,only:pca
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(neighborhood_components_analysis)::model
  type(pca)::initializer
  type(legacy_random_state)::rng,copy
  real(dp)::x(24,5),first,second
  real(dp),allocatable::z(:,:),before(:,:)
  integer::i,j,y(24)
  do j=1,5
    do i=1,24
      x(i,j)=sin(.17_dp*i*j)+cos(.11_dp*i+.3_dp*j)
    end do
  end do
  y=mod([(i,i=1,24)],2)
  model%n_components=2;model%init='pca';model%max_iter=1;model%random_state=-1
  initializer%n_components=2;initializer%svd_solver='auto'
  call rng%seed(42);first=rng%normal();copy=rng
  call initializer%fit(x,random_state=copy)
  z=model%fit_transform(x,y,random_state=rng)
  call require(all(model%initial_components_==initializer%components_),'NCA uses shared PCA implementation')
  first=rng%normal();second=copy%normal()
  call require(first==second,'NCA PCA preserves deterministic solver Gaussian cache')
  model%init='random';call rng%seed(42);first=rng%normal();copy=rng
  call model%fit(x,y,random_state=rng)
  do i=1,2
    do j=1,5
      first=copy%normal()
      call require(first==model%initial_components_(i,j),'NCA random initialization uses row-major shared draws')
    end do
  end do
  call require(rng%raw_uint32()==copy%raw_uint32(),'NCA shared random initializer tail')
  before=model%components_;model%warm_start=.true.;copy=rng
  call model%fit(x,y,random_state=rng)
  call require(all(model%initial_components_==before),'NCA shared-stream warm start')
  first=rng%normal();second=copy%normal()
  call require(first==second,'NCA warm start consumes no initialization draws')
  print *,'NCA shared streams and PCA dispatch: PASS'
end program
