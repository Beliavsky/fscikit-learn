program reference_kmeans_search_driver
 use sklearn_common,only:dp,require
 use sklearn_cluster,only:kmeans,mini_batch_kmeans,bisecting_kmeans
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_search,only:grid_search_cv,randomized_search_cv,halving_grid_search_cv,halving_random_search_cv,param
 use sklearn_search_adapters,only:search_classifier
 implicit none
 class(grid_search_cv),allocatable::search
 type(kmeans)::k
 type(mini_batch_kmeans)::m
 type(bisecting_kmeans)::b
 real(dp)::x(48,3),q(5,3),w(48),before(2,3),value
 real(dp),allocatable::dist(:,:),pred(:),centers(:,:)
 integer,allocatable::labels(:)
 integer::kind,family,initial,with_y,weighted,trained,seed,ios,best_iter,best_runs,i
 do
  read(*,*,iostat=ios)kind,family,initial,with_y,weighted,trained,seed
  if(ios<0)exit
  call require(ios==0,'invalid KMeans search request')
  read(*,*)x;read(*,*)q;read(*,*)w
  select case(family)
  case(0);allocate(grid_search_cv::search)
  case(1);allocate(randomized_search_cv::search)
  case(2);allocate(halving_grid_search_cv::search)
  case(3);allocate(halving_random_search_cv::search)
  end select
  select case(kind)
  case(0)
   k=kmeans(n_clusters=2,n_init=0,max_iter=4,random_state=seed)
   if(seed==42)k%algorithm='elkan'
   if(initial==1)k%initial_centers=x(:2,:)
   if(initial==2)then
    k%init='callable';k%init_callback=>initialize
   end if
   if(trained==1)call k%fit(x)
   allocate(search%estimator,source=k)
  case(1)
   m=mini_batch_kmeans(n_clusters=2,max_iter=4,batch_size=8,init_size=7,random_state=seed,max_no_improvement=-1, &
    reassignment_ratio=.15_dp,compute_labels=seed/=42)
   if(initial==1)m%initial_centers=x(:2,:)
   if(initial==2)then
    m%init='callable';m%init_callback=>initialize
   end if
   if(trained==1)then
    call m%partial_fit(x);call m%fit(x)
   end if
   allocate(search%estimator,source=m)
  case(2)
   b=bisecting_kmeans(n_clusters=2,n_init=1,max_iter=4,random_state=seed)
   if(seed==42)then
    b%algorithm='elkan';b%bisecting_strategy='largest_cluster'
   end if
   if(initial==1)b%init='k-means++'
   if(initial==2)then
    b%init='callable';b%init_callback=>initialize
   end if
   if(trained==1)call b%fit(x)
   allocate(search%estimator,source=b)
  end select
  if(trained==1)then
   select type(model=>search%estimator)
   type is(kmeans);before=model%cluster_centers_
   type is(mini_batch_kmeans);before=model%cluster_centers_
   type is(bisecting_kmeans);before=model%cluster_centers_
   end select
  end if
  call require(.not.search_classifier(search%estimator),'KMeans search retains non-classifier tags')
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
  search%param_grid(1)%axes(1)%name='max_iter';search%param_grid(1)%axes(1)%values=[param(2),param(5)]
  search%param_grid(1)%axes(2)%name='n_init';search%param_grid(1)%axes(2)%values=[param(1),param(3)]
  search%cv=3;search%return_train_score=.true.
  select type(search)
  class is(randomized_search_cv);search%n_iter=3;search%random_state=seed
  class is(halving_grid_search_cv)
   search%min_resources=12;search%max_resources=48;search%factor=2;search%random_state=seed
   select type(search)
   type is(halving_random_search_cv);search%n_candidates=4
   end select
  end select
  select case(with_y)
  case(0)
   if(weighted==0)then
    call search%fit(x)
   else
    call search%fit(x,sample_weight=w)
   end if
   value=search%score(q)
  case(1)
   if(weighted==0)then
    call search%fit(x,spread(1._dp,1,48))
   else
    call search%fit(x,spread(1._dp,1,48),sample_weight=w)
   end if
   value=search%score(q,[0._dp])
  case(2)
   if(weighted==0)then
    call search%fit(x,spread(1,1,48))
   else
    call search%fit(x,spread(1,1,48),sample_weight=w)
   end if
   value=search%score(q,[0])
  end select
  labels=search%predict_class(q);pred=search%predict(q);dist=search%transform(q)
  call require(all(pred==real(labels,dp)),'search typed cluster labels agree')
  select type(model=>search%best_estimator_)
  type is(kmeans);best_iter=model%max_iter;best_runs=model%n_init;centers=model%cluster_centers_
  type is(mini_batch_kmeans);best_iter=model%max_iter;best_runs=model%n_init;centers=model%cluster_centers_
  type is(bisecting_kmeans);best_iter=model%max_iter;best_runs=model%n_init;centers=model%cluster_centers_
  end select
  if(trained==1)then
   select type(model=>search%estimator)
   type is(kmeans);call require(all(before==model%cluster_centers_),'KMeans prototype remains fitted and unchanged')
   type is(mini_batch_kmeans);call require(all(before==model%cluster_centers_),'MiniBatch prototype remains fitted and unchanged')
   type is(bisecting_kmeans);call require(all(before==model%cluster_centers_),'bisecting prototype remains fitted and unchanged')
   end select
  end if
  print *,size(search%cv_results_%params),search%best_index_,search%best_score_,value,best_iter,best_runs
  print *,search%cv_results_%split_test_score;print *,search%cv_results_%split_train_score
  print *,search%cv_results_%mean_test_score;print *,search%cv_results_%std_test_score;print *,search%cv_results_%rank_test_score
  print *,labels;print *,dist;print *,centers
  select type(search)
  class is(halving_grid_search_cv);print *,search%n_iterations_;print *,search%n_resources_;print *,search%n_candidates_
  class default;print *,0;print *;print *
  end select
  deallocate(search)
 end do
contains
 function initialize(x,n_clusters,random_state)result(centers)
  real(dp),intent(in)::x(:,:)
  integer,intent(in)::n_clusters
  type(legacy_random_state),intent(inout)::random_state
  real(dp),allocatable::centers(:,:)
  integer::r,c
  call require(n_clusters==2,'search callback requests two centers')
  centers=x([minloc(x(:,1),dim=1),maxloc(x(:,1),dim=1)],:)
  do r=1,n_clusters
   do c=1,size(x,2);centers(r,c)=centers(r,c)+.01_dp*random_state%normal();end do
  end do
 end function
end program
