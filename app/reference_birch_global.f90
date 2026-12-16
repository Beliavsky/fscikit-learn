program reference_birch_global
 use sklearn_common,only:dp
 use sklearn_cluster,only:birch,kmeans,mini_batch_kmeans,bisecting_kmeans,dbscan,optics,hdbscan, &
  agglomerative_clustering,mean_shift,affinity_propagation,spectral_clustering
 use sklearn_birch_estimators,only:make_clusterer
 use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_search_adapters,only:reset_search_clone
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type::spy_model
  integer::offset=7,calls=0
  real(dp),allocatable::last_x(:,:)
 end type
 type(birch)::model,empty,inner
 type(kmeans)::km
 type(mini_batch_kmeans)::mb
 type(bisecting_kmeans)::bis
 type(dbscan)::db
 type(optics)::op
 type(hdbscan)::hd
 type(agglomerative_clustering)::ag
 type(mean_shift)::ms
 type(affinity_propagation)::ap
 type(spectral_clustering)::sp
 type(gaussian_mixture)::gm
 type(bayesian_gaussian_mixture)::bg
 type(pipeline)::pipe,empty_pipe
 type(standard_scaler)::scale
 type(spy_model)::spy
 real(dp),allocatable::x(:,:),q(:,:),distance(:,:)
 integer,allocatable::predict(:)
 integer::n,p,m,family,mode,sparse,compute,i,ios,cut,calls,count
 real(dp)::threshold
 do
  read(*,*,iostat=ios)n,p,m,family,mode,sparse,compute,threshold
  if(ios/=0)exit
  allocate(x(n,p),q(m,p));do i=1,n;read(*,*)x(i,:);end do
  do i=1,m;read(*,*)q(i,:);end do
  model=empty;model%threshold=threshold;model%branching_factor=3;model%compute_labels=compute==1
  km%n_clusters=2;km%n_init=1;km%random_state=42;km%max_iter=30
  select case(family)
  case(1);ag%n_clusters=2;ag%linkage='average';model%n_clusters_estimator=make_clusterer(ag)
  case(2);model%n_clusters_estimator=make_clusterer(km)
  case(3);db%eps=1.4_dp;db%min_samples=2;model%n_clusters_estimator=make_clusterer(db)
  case(4)
   op%min_samples=2;op%min_cluster_size=2;op%cluster_method='dbscan';op%eps=1.4_dp
   model%n_clusters_estimator=make_clusterer(op)
  case(5);hd%min_samples=2;hd%min_cluster_size=2;model%n_clusters_estimator=make_clusterer(hd)
  case(6);ms%bandwidth=1.4_dp;ms%max_iter=30;model%n_clusters_estimator=make_clusterer(ms)
  case(7)
   ap%preference=-5;ap%damping=.7_dp;ap%max_iter=50;ap%convergence_iter=10;ap%random_state=42
   model%n_clusters_estimator=make_clusterer(ap)
  case(8)
   sp%n_clusters=2;sp%n_init=1;sp%random_state=42;sp%gamma=.4_dp;sp%assign_labels='cluster_qr';sp%eigen_solver='arpack';sp%eigen_tol=0
   model%n_clusters_estimator=make_clusterer(sp)
  case(9)
   mb%n_clusters=2;mb%n_init=1;mb%random_state=42;mb%max_iter=3;mb%batch_size=7
   model%n_clusters_estimator=make_clusterer(mb)
  case(10);bis%n_clusters=2;bis%n_init=1;bis%random_state=42;bis%max_iter=30;model%n_clusters_estimator=make_clusterer(bis)
  case(11);inner%threshold=.25_dp;inner%branching_factor=3;inner%n_clusters=0;model%n_clusters_estimator=make_clusterer(inner)
  case(12)
   pipe=empty_pipe;scale%with_mean=.false.;allocate(pipe%steps(2));pipe%steps(1)%name='scale';pipe%steps(2)%name='km'
   allocate(pipe%steps(1)%model,source=scale);allocate(pipe%steps(2)%model,source=km);model%n_clusters_estimator=make_clusterer(pipe)
  case(13)
   gm%n_components=2;gm%covariance_type='diag';gm%init_params='random';gm%random_state=42;gm%max_iter=10
   model%n_clusters_estimator=make_clusterer(gm)
  case(14)
   bg%n_components=2;bg%covariance_type='diag';bg%init_params='random';bg%random_state=42;bg%max_iter=10
   model%n_clusters_estimator=make_clusterer(bg)
  case(15);model%n_clusters_estimator=make_clusterer(spy,fit_predict=fit_spy,reset=reset_spy)
  end select
  cut=n/2
  if(mode==0.or.mode==3)then
   if(sparse==0)then;call model%fit(x);else;call model%fit(csr_from_dense(x));end if
  else
   if(sparse==0)then;call model%partial_fit(x(:cut,:));call model%partial_fit(x(cut+1:,:))
   else;call model%partial_fit(csr_from_dense(x(:cut,:)));call model%partial_fit(csr_from_dense(x(cut+1:,:)));end if
   if(mode==2)call model%partial_fit()
  end if
  if(mode==3)then
   call reset_search_clone(model)
   if(sparse==0)then;call model%partial_fit(x(n-2:,:));else;call model%partial_fit(csr_from_dense(x(n-2:,:)));end if
  end if
  if(sparse==0)then;predict=model%predict(q);distance=model%transform(q)
  else;predict=model%predict(csr_from_dense(q));distance=model%transform(csr_from_dense(q));end if
  write(*,'(*(es26.17e3,1x))')transpose(model%subcluster_centers_)
  write(*,'(*(i0,1x))')model%subcluster_labels_
  count=0
  if(allocated(model%labels_))then;write(*,'(*(i0,1x))')model%labels_;count=size(model%labels_)
  else;write(*,*);end if
  write(*,'(*(i0,1x))')predict
  write(*,'(*(es26.17e3,1x))')transpose(distance)
  calls=0
  select type(s=>model%n_clusters_estimator%estimator);type is(spy_model);calls=s%calls;end select
  write(*,'(*(i0,1x))')model%n_features_in_,size(model%subcluster_centers_,1),count,calls,merge(1,0,model%insufficient_subclusters_)
  select type(s=>model%n_clusters_estimator%estimator)
  type is(spy_model);write(*,'(*(es26.17e3,1x))')transpose(s%last_x)
  class default;write(*,*)
  end select
  deallocate(x,q)
 end do
contains
 function fit_spy(estimator,a)result(v)
  class(*),intent(inout)::estimator
  real(dp),intent(in)::a(:,:)
  integer,allocatable::v(:)
  integer::i
  select type(estimator)
  type is(spy_model)
   estimator%calls=estimator%calls+1;estimator%last_x=a
   v=[(estimator%offset+estimator%calls+mod(i-1,3),i=1,size(a,1))]
  end select
 end function
 subroutine reset_spy(estimator)
  class(*),intent(inout)::estimator
  select type(estimator)
  type is(spy_model)
   estimator%calls=0;if(allocated(estimator%last_x))deallocate(estimator%last_x)
  end select
 end subroutine
end program
