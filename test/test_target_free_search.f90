program test_target_free_search
 use sklearn_common,only:dp,require
 use sklearn_decomposition,only:pca,factor_analysis,latent_dirichlet_allocation,nmf
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_search,only:grid_search_cv,randomized_search_cv,halving_grid_search_cv,halving_random_search_cv,param
 use sklearn_frozen,only:frozen_estimator
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(pipeline),target::model,nested
 type(standard_scaler)::scale
 type(pca),target::principal
 type(factor_analysis),target::factor
 type(latent_dirichlet_allocation),target::topics
 type(frozen_estimator)::frozen
 type(nmf)::nonnegative
 class(grid_search_cv),allocatable::search
 type(csr_matrix)::sparse
 real(dp)::x(36,4)
 real(dp),allocatable::z(:,:),samples(:),roundtrip(:,:)
 real(dp)::value
 integer::i,kind,family
 do i=1,36
  x(i,:)=[1.2_dp+sin(real(i,dp)),1.2_dp+cos(.7_dp*i),1.2_dp+sin(.37_dp*i),1.2_dp+cos(.21_dp*i)]
 end do
 principal%n_components=2;factor%n_components=2;factor%max_iter=1
 topics%n_components=2;topics%max_iter=1
 do kind=0,2
  model=pipeline();allocate(model%steps(2));scale=standard_scaler();scale%with_mean=.false.
  model%steps(1)%name='scale';allocate(model%steps(1)%model,source=scale);model%steps(2)%name='reduce'
  select case(kind)
  case(0);allocate(model%steps(2)%model,source=principal)
  case(1);allocate(model%steps(2)%model,source=factor)
  case(2);allocate(model%steps(2)%model,source=topics)
  end select
  call model%fit(x);value=model%score(x)
  call require(abs(model%score(x,[0._dp])-value)<1.e-10_dp,'generative Pipeline ignores score targets')
  if(kind<2)then
   samples=model%score_samples(x)
   call require(abs(sum(samples)/36-value)<1.e-10_dp,'Pipeline likelihood is mean sample score')
  end if
  nested=pipeline();allocate(nested%steps(1));nested%steps(1)%name='inner';allocate(nested%steps(1)%model,source=model)
  call nested%fit(x);call require(abs(nested%score(x)-value)<1.e-10_dp,'nested target-free score')
 end do
 sparse=csr_from_dense(x);model=pipeline();allocate(model%steps(1));model%steps(1)%name='lda'
 allocate(model%steps(1)%model,source=topics);call model%fit(sparse)
 call topics%fit(sparse);call require(abs(model%score(sparse)-topics%score(sparse))<1.e-10_dp,'CSR LDA Pipeline score')
 call factor%fit(x);call frozen%set_params(factor)
 call require(abs(frozen%score(x)-factor%score(x))<1.e-10_dp,'frozen FactorAnalysis likelihood')
 call topics%fit(x);call frozen%set_params(topics)
 call require(abs(frozen%score(x)-topics%score(x))<1.e-10_dp,'frozen LDA likelihood')
 call require(abs(frozen%score(sparse)-topics%score(sparse))<1.e-10_dp,'frozen CSR LDA likelihood')
 call frozen%set_params(model)
 call require(abs(frozen%score(sparse)-model%score(sparse))<1.e-10_dp,'frozen Pipeline preserves CSR scoring')
 do family=0,3
  select case(family)
  case(0);allocate(grid_search_cv::search)
  case(1);allocate(randomized_search_cv::search)
  case(2);allocate(halving_grid_search_cv::search)
  case(3);allocate(halving_random_search_cv::search)
  end select
  allocate(search%estimator,source=principal);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='n_components';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
  search%cv=2
  select type(search)
  class is(halving_grid_search_cv);search%min_resources=18;search%max_resources=36;search%factor=2
  class is(randomized_search_cv);search%n_iter=2
  end select
  call search%fit(x);value=search%score(x);z=search%transform(x);samples=search%score_samples(x)
  roundtrip=search%inverse_transform(z)
  call require(size(z,1)==36.and.size(roundtrip,2)==4,'target-free search transformation delegation')
  call require(abs(value-sum(samples)/36)<1.e-10_dp,'target-free search mean likelihood')
  deallocate(search)
 end do
 allocate(grid_search_cv::search);nonnegative%n_components=2;nonnegative%max_iter=2;nonnegative%init='random'
 allocate(search%estimator,source=nonnegative);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='n_components';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
 search%cv=2;search%scorer_func=>energy;call search%fit(x)
 call require(search%score(x)<0,'explicit target-free estimator scorer')
 print *,'target-free search native passed'
contains
 function energy(estimator,features,yr,yi)result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::features(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp)::value
  real(dp),allocatable::mapped(:,:)
  call require(.not.present(yr).and..not.present(yi),'target-free callback receives absent targets')
  select type(estimator)
  type is(nmf);mapped=estimator%transform(features)
  class default;call require(.false.,'unexpected energy estimator')
  end select
  value=-sum(mapped*mapped)/size(features,1)
 end function
end program
