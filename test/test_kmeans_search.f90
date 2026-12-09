program test_kmeans_search
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:kmeans,mini_batch_kmeans,bisecting_kmeans
 use sklearn_kmeans_search,only:set_kmeans_parameter
 use sklearn_search_adapters,only:search_classifier,reset_search_clone
 use sklearn_search,only:grid_search_cv,randomized_search_cv,halving_grid_search_cv,halving_random_search_cv,param
 implicit none
 type(kmeans)::k
 type(mini_batch_kmeans)::m,fresh
 type(bisecting_kmeans)::b
 class(grid_search_cv),allocatable::search
 real(dp)::x(48,3),w(48),score
 real(dp),allocatable::distance(:,:),prediction(:)
 integer,allocatable::labels(:)
 integer::i,family,kind
 logical::handled
 character(40)::action
 do i=1,48
  x(i,:)=[sin(real(i,dp)),cos(.7_dp*i),sin(.37_dp*i)]+mod(i,3)*3._dp
 end do
 w=1;w(1:48:7)=0;call get_command_argument(1,action)
 k%n_clusters=2;k%n_init=1;k%initial_centers=x(:2,:);call k%fit(x)
 call reset_search_clone(k)
 call require(.not.allocated(k%cluster_centers_).and.allocated(k%initial_centers),'KMeans clone retains fixed constructor arrays only')
 m=mini_batch_kmeans(n_clusters=2,batch_size=8,max_iter=2,random_state=7,reassignment_ratio=0._dp)
 fresh=m;call m%partial_fit(x,w);call reset_search_clone(m)
 call require(.not.allocated(m%cluster_centers_).and..not.allocated(m%counts_).and.m%n_steps_==0,'MiniBatch clone clears fitted state')
 call m%partial_fit(x,w);call fresh%partial_fit(x,w)
 call require(all(m%cluster_centers_==fresh%cluster_centers_),'MiniBatch clone clears private cached generator')
 b=bisecting_kmeans(n_clusters=2,n_init=1,random_state=7);call b%fit(x);call reset_search_clone(b)
 call require(.not.allocated(b%cluster_centers_).and..not.allocated(b%tree_centers_).and.b%node_count_==0,'bisection clone clears hierarchy')
 call set_kmeans_parameter(k,'n_init',param('auto'),handled);call require(handled.and.k%n_init==0,'KMeans auto restart parameter')
 call set_kmeans_parameter(k,'init',param('random'),handled);call require(.not.allocated(k%initial_centers),'string initialization replaces fixed centers')
 call set_kmeans_parameter(m,'init_size',param(),handled);call require(m%init_size==0,'MiniBatch None initialization size')
 call set_kmeans_parameter(m,'max_no_improvement',param(),handled);call require(m%max_no_improvement==-1,'MiniBatch None no-improvement threshold')
 if(len_trim(action)>0)then
  select case(trim(action))
  case('zero_n_init');call set_kmeans_parameter(k,'n_init',param(0),handled)
  case('bisect_auto');call set_kmeans_parameter(b,'n_init',param('auto'),handled)
  case('zero_init_size');call set_kmeans_parameter(m,'init_size',param(0),handled)
  case('negative_no_improvement');call set_kmeans_parameter(m,'max_no_improvement',param(-1),handled)
  case('proba','decision','samples','inverse','no_refit')
  case default;call require(.false.,'unknown KMeans search guard')
  end select
  if(action/='proba'.and.action/='decision'.and.action/='samples'.and.action/='inverse'.and.action/='no_refit') &
   call require(.false.,'invalid KMeans search parameter unexpectedly accepted')
 end if
 do family=0,3
  do kind=0,2
   select case(family)
   case(0);allocate(grid_search_cv::search)
   case(1);allocate(randomized_search_cv::search)
   case(2);allocate(halving_grid_search_cv::search)
   case(3);allocate(halving_random_search_cv::search)
   end select
   select case(kind)
   case(0);k=kmeans(n_clusters=2,n_init=1,max_iter=4,random_state=7);allocate(search%estimator,source=k)
   case(1);allocate(search%estimator,source=m)
   case(2);allocate(search%estimator,source=b)
   end select
   call require(.not.search_classifier(search%estimator),'KMeans family retains non-classifier search tags')
   allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
   search%param_grid(1)%axes(1)%name='n_clusters';search%param_grid(1)%axes(1)%values=[param(2),param(3)]
   search%cv=3
   select type(search)
   class is(randomized_search_cv);search%n_iter=2
   class is(halving_grid_search_cv);search%min_resources=16;search%max_resources=48;search%factor=2
   end select
   if(action=='no_refit')search%refit=.false.
   call search%fit(x,sample_weight=w)
   if(action=='proba')distance=search%predict_proba(x)
   if(action=='decision')distance=search%decision_function(x)
   if(action=='samples')prediction=search%score_samples(x)
   if(action=='inverse')distance=search%inverse_transform(x)
   labels=search%predict_class(x);prediction=search%predict(x);distance=search%transform(x);score=search%score(x)
   call require(all(prediction==real(labels,dp)),'real/integer clustering predictions agree')
   call require(size(distance,1)==48.and.size(distance,2)>=2,'search delegates cluster distances')
   call require(score<=0,'search delegates negative clustering inertia')
   deallocate(search)
  end do
 end do
 print '(a)','KMeans family search native passed'
end program
