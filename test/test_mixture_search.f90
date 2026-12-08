program test_mixture_search
 use sklearn_common,only:dp,require
 use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
 use sklearn_mixture_search,only:reset_mixture_fit,set_mixture_parameter
 use sklearn_search_adapters,only:search_classifier,reset_search_clone
 use sklearn_search,only:grid_search_cv,randomized_search_cv,halving_grid_search_cv,halving_random_search_cv,param
 implicit none
 type(gaussian_mixture)::g
 type(bayesian_gaussian_mixture)::b
 class(grid_search_cv),allocatable::search
 real(dp)::x(48,3),identity(3,3),score
 real(dp),allocatable::prob(:,:),ll(:),pred(:)
 integer,allocatable::labels(:)
 integer::i,family,kind
 logical::handled
 do i=1,48
  x(i,:)=[sin(real(i,dp)),cos(.7_dp*i),sin(.37_dp*i)]+merge(0._dp,4._dp,i<25)
 end do
 identity=0
 do i=1,3
  identity(i,i)=1
 end do
 g%n_components=2;g%max_iter=4;g%warm_start=.true.;g%weights_init=[.4_dp,.6_dp]
 g%means_init=x(:2,:);g%precisions_init=spread(identity,3,2);call g%fit(x)
 call reset_search_clone(g)
 call require(.not.allocated(g%means_).and.g%n_features_in_==0,'Gaussian search clone clears learned state')
 call require(allocated(g%weights_init).and.allocated(g%means_init).and.allocated(g%precisions_init),'Gaussian constructor arrays survive cloning')
 call set_mixture_parameter(g,'weights_init',param(),handled)
 call require(handled.and..not.allocated(g%weights_init),'Gaussian None initial weights')
 call set_mixture_parameter(g,'means_init',param(),handled)
 call set_mixture_parameter(g,'precisions_init',param(),handled)
 b%n_components=2;b%max_iter=4;b%warm_start=.true.;b%mean_prior=[.1_dp,.2_dp,.3_dp];b%covariance_prior=identity
 call b%fit(x);call reset_search_clone(b)
 call require(.not.allocated(b%means_).and.b%n_features_in_==0,'Bayesian search clone clears learned state')
 call require(all(b%mean_prior==[.1_dp,.2_dp,.3_dp]).and.all(b%covariance_prior==identity),'Bayesian clone preserves prior arrays')
 call set_mixture_parameter(b,'mean_precision_prior',param(),handled)
 call require(handled.and.b%mean_precision_prior==1,'Bayesian None precision prior')
 call set_mixture_parameter(b,'weight_concentration_prior',param(),handled)
 call set_mixture_parameter(b,'degrees_of_freedom_prior',param(),handled)
 call require(b%weight_concentration_prior==0.and.b%degrees_of_freedom_prior==0,'Bayesian automatic scalar priors')
 do family=0,3
  do kind=0,1
   select case(family)
   case(0);allocate(grid_search_cv::search)
   case(1);allocate(randomized_search_cv::search)
   case(2);allocate(halving_grid_search_cv::search)
   case(3);allocate(halving_random_search_cv::search)
   end select
   if(kind==0)then
    allocate(search%estimator,source=g)
   else
    allocate(search%estimator,source=b)
   end if
   call require(.not.search_classifier(search%estimator),'mixtures remain non-classifiers')
   allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
   search%param_grid(1)%axes(1)%name='n_components';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
   search%cv=3
   select type(search)
   class is(randomized_search_cv);search%n_iter=2
   class is(halving_grid_search_cv);search%min_resources=16;search%max_resources=48;search%factor=2
   end select
   call search%fit(x);score=search%score(x);ll=search%score_samples(x);prob=search%predict_proba(x)
   labels=search%predict_class(x);pred=search%predict(x)
   call require(abs(score-sum(ll)/48)<1.e-10_dp,'search delegates mixture likelihood')
   call require(all(pred==real(labels,dp)).and.all(labels==maxloc(prob,dim=2)-1),'search component predictions and posterior agree')
   call require(maxval(abs(sum(prob,dim=2)-1))<1.e-12_dp,'search posterior normalizes')
   deallocate(search)
  end do
 end do
 print '(a)','mixture search native passed'
end program
