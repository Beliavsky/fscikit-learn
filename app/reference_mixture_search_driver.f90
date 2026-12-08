program reference_mixture_search_driver
 use sklearn_common,only:dp,require
 use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
 use sklearn_search,only:grid_search_cv,randomized_search_cv,halving_grid_search_cv,halving_random_search_cv,param
 use sklearn_search_adapters,only:search_classifier
 implicit none
 class(grid_search_cv),allocatable::search
 type(gaussian_mixture)::g
 type(bayesian_gaussian_mixture)::b
 real(dp),allocatable::x(:,:),q(:,:),before(:,:),prob(:,:),ll(:),prediction(:)
 real(dp)::identity(3,3),value,reg
 integer,allocatable::labels(:)
 integer::kind,family,cov,init,with_y,trained,seed,n,ios,i,ncomp,nc
 character(16),parameter::covs(4)=[character(16)::'full','tied','diag','spherical']
 character(20),parameter::inits(4)=[character(20)::'kmeans','random','random_from_data','k-means++']
 identity=0
 do i=1,3
  identity(i,i)=.5_dp
 end do
 do
  read(*,*,iostat=ios)kind,family,cov,init,with_y,trained,seed
  if(ios<0)exit
  call require(ios==0,'invalid mixture search request')
  n=48;allocate(x(n,3),q(5,3));read(*,*)x;read(*,*)q
  select case(family)
  case(0);allocate(grid_search_cv::search)
  case(1);allocate(randomized_search_cv::search)
  case(2);allocate(halving_grid_search_cv::search)
  case(3);allocate(halving_random_search_cv::search)
  end select
  if(kind==0)then
   g=gaussian_mixture(n_components=2,max_iter=4,random_state=seed,reg_covar=1.e-4_dp,covariance_type=covs(cov),init_params=inits(init),warm_start=.true.)
   if(trained==1)call g%fit(x)
   allocate(search%estimator,source=g)
   if(trained==1)before=g%means_
  else
   b=bayesian_gaussian_mixture(n_components=2,max_iter=4,random_state=seed,reg_covar=1.e-4_dp,covariance_type=covs(cov),init_params=inits(init),warm_start=.true.)
   b%mean_prior=[.1_dp,.2_dp,.3_dp];b%covariance_prior=identity;b%mean_precision_prior=2
   b%weight_concentration_prior=.7_dp;b%degrees_of_freedom_prior=5
   if(trained==1)call b%fit(x)
   allocate(search%estimator,source=b)
   if(trained==1)before=b%means_
  end if
  call require(.not.search_classifier(search%estimator),'mixture search uses non-classifier folds')
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
  search%param_grid(1)%axes(1)%name='n_components';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
  search%param_grid(1)%axes(2)%name='reg_covar';search%param_grid(1)%axes(2)%values=[param(1.e-4_dp),param(.05_dp)]
  search%cv=3;search%return_train_score=.true.
  select type(search)
  class is(randomized_search_cv);search%n_iter=3;search%random_state=seed
  class is(halving_grid_search_cv)
   search%min_resources=16;search%max_resources=48;search%factor=2;search%random_state=seed
   select type(search)
   type is(halving_random_search_cv);search%n_candidates=4
   end select
  end select
  select case(with_y)
  case(0);call search%fit(x);value=search%score(q)
  case(1);call search%fit(x,spread(1._dp,1,n));value=search%score(q,[0._dp])
  case(2);call search%fit(x,spread(1,1,n));value=search%score(q,[0])
  end select
  ll=search%score_samples(q);prob=search%predict_proba(q);labels=search%predict_class(q);prediction=search%predict(q)
  call require(all(prediction==real(labels,dp)),'typed real/integer component label agreement')
  select type(model=>search%best_estimator_)
  type is(gaussian_mixture);ncomp=model%n_components;reg=model%reg_covar
  type is(bayesian_gaussian_mixture);ncomp=model%n_components;reg=model%reg_covar
  end select
  if(trained==1)then
   select type(model=>search%estimator)
   type is(gaussian_mixture);call require(all(model%means_==before),'Gaussian prototype unchanged')
   type is(bayesian_gaussian_mixture);call require(all(model%means_==before),'Bayesian prototype unchanged')
   end select
   deallocate(before)
  end if
  nc=size(search%cv_results_%params)
  print *,nc,search%best_index_,search%best_score_,value,ncomp,reg
  print *,search%cv_results_%split_test_score;print *,search%cv_results_%split_train_score
  print *,search%cv_results_%mean_test_score;print *,search%cv_results_%std_test_score
  print *,search%cv_results_%rank_test_score;print *,labels;print *,prob;print *,ll
  select type(search)
  class is(halving_grid_search_cv);print *,search%n_iterations_;print *,search%n_resources_;print *,search%n_candidates_
  class default;print *,0;print *;print *
  end select
  deallocate(search,x,q)
 end do
end program
