program target_free_search_invalid_driver
 use sklearn_common,only:dp
 use sklearn_search,only:grid_search_cv,randomized_search_cv,halving_grid_search_cv,halving_random_search_cv,param
 use sklearn_decomposition,only:pca,factor_analysis,latent_dirichlet_allocation,nmf
 use sklearn_linear_model,only:logistic_regression
 use sklearn_pipeline,only:pipeline
 use sklearn_frozen,only:frozen_estimator
 implicit none
 class(grid_search_cv),allocatable::search
 type(pca),target::principal
 type(factor_analysis),target::factor
 type(latent_dirichlet_allocation)::topics
 type(nmf)::nonnegative
 type(logistic_regression)::classifier
 type(pipeline)::chain
 type(frozen_estimator)::frozen
 real(dp)::x(36,4),weights(36),value
 real(dp),allocatable::z(:,:),samples(:),v(:)
 integer::mode,family,i
 character(12)::arg
 call get_command_argument(1,arg);read(arg,*)mode
 call get_command_argument(2,arg);read(arg,*)family
 do i=1,36
  x(i,:)=[1.2_dp+sin(real(i,dp)),1.2_dp+cos(.7_dp*i),1.2_dp+sin(.37_dp*i),1.2_dp+cos(.21_dp*i)]
 end do
 weights=1;principal%n_components=2;factor%n_components=2;factor%max_iter=1;topics%n_components=2;topics%max_iter=1
 nonnegative%n_components=2;nonnegative%max_iter=1;nonnegative%init='random'
 select case(family)
 case(0);allocate(grid_search_cv::search)
 case(1);allocate(randomized_search_cv::search)
 case(2);allocate(halving_grid_search_cv::search)
 case(3);allocate(halving_random_search_cv::search)
 end select
 allocate(search%estimator,source=principal);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='n_components';search%param_grid(1)%axes(1)%values=[param(1),param(2)];search%cv=2
 select type(search)
 class is(randomized_search_cv);search%n_iter=2
 class is(halving_grid_search_cv);search%factor=2;search%min_resources=18;search%max_resources=36
 end select
 select case(mode)
 case(0)
  deallocate(search%estimator);allocate(search%estimator,source=nonnegative);call search%fit(x)
 case(1)
  allocate(chain%steps(1));chain%steps(1)%name='nmf';allocate(chain%steps(1)%model,source=nonnegative)
  call chain%fit(x);value=chain%score(x)
 case(2)
  allocate(chain%steps(1));chain%steps(1)%name='lda';allocate(chain%steps(1)%model,source=topics)
  call chain%fit(x);samples=chain%score_samples(x)
 case(3,16,17,18)
  search%refit=.false.;call search%fit(x)
  select case(mode)
  case(3);value=search%score(x)
  case(16);z=search%transform(x)
  case(17);z=search%inverse_transform(x(:,:2))
  case(18);samples=search%score_samples(x)
  end select
 case(4);value=search%score(x)
 case(5);call search%fit(x);v=search%predict(x)
 case(6);call search%fit(x,sample_weight=weights)
 case(7)
  deallocate(search%estimator);allocate(search%estimator,source=classifier)
  deallocate(search%param_grid(1)%axes);allocate(search%param_grid(1)%axes(0));call search%fit(x)
 case(8)
  search%scoring='neg_mean_squared_error';call search%fit(x)
 case(9)
  call principal%fit(x);call frozen%set_params(principal)
  deallocate(search%estimator);allocate(search%estimator,source=frozen)
  deallocate(search%param_grid(1)%axes);allocate(search%param_grid(1)%axes(0));call search%fit(x)
 case(10)
  deallocate(search%estimator);allocate(search%estimator,source=topics);call search%fit(x);z=search%inverse_transform(x(:,:2))
 case(11)
  deallocate(search%estimator);allocate(search%estimator,source=nonnegative);search%scorer_func=>energy
  call search%fit(x);samples=search%score_samples(x)
 case(12)
  allocate(chain%steps(1));chain%steps(1)%name='pca';allocate(chain%steps(1)%model,source=principal)
  call chain%fit(x);value=chain%score(x,weights,sample_weight=weights)
 case(13)
  call factor%fit(x);call frozen%set_params(factor);value=frozen%score(x,weights,sample_weight=weights)
 case(14);call search%fit(x,[0._dp])
 case(19);z=search%transform(x)
 case(20);samples=search%score_samples(x)
 case(21)
  allocate(chain%steps(1));chain%steps(1)%name='keep';chain%steps(1)%action='passthrough'
  call chain%fit(x);value=chain%score(x)
 case(22)
  call frozen%set_params(principal);value=frozen%score(x)
 end select
 print *,'unexpected accepted invalid target-free operation'
contains
 function energy(estimator,features,yr,yi)result(value)
  class(*),intent(in)::estimator
  real(dp),intent(in)::features(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp)::value
  real(dp),allocatable::mapped(:,:)
  select type(estimator)
  type is(nmf);mapped=estimator%transform(features)
  end select
  value=-sum(mapped*mapped)/size(features,1)
 end function
end program
