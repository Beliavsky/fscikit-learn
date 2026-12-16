program test_birch_global
 use sklearn_common,only:dp,require
 use sklearn,only:birch,make_clusterer,clusterer_box,kmeans,dbscan,agglomerative_clustering
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search,only:grid_search_cv
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type::spy_model
  integer::offset=7,calls=0
  real(dp),allocatable::last_x(:,:)
 end type
 type(spy_model)::spy
 type(birch)::model,inner
 type(agglomerative_clustering)::agg
 type(clusterer_box)::box
 type(parameter_set)::settings
 type(grid_search_cv)::search
 real(dp)::x(18,3)
 integer,allocatable::old(:),labels(:)
 integer::i
 character(32)::guard
 do i=1,18;x(i,:)=[real(i,dp)/2,real(mod(i,3),dp)/3,real(mod(i,2),dp)];end do
 call get_command_argument(1,guard)
 model%threshold=.01_dp;model%branching_factor=2;model%n_clusters=1000
 select case(guard)
 case('unsupported');box=make_clusterer(spy);error stop 'unsupported adapter accepted'
 case('missing_reset');box=make_clusterer(spy,fit_predict=fit_spy);error stop 'missing reset accepted'
 case('empty');allocate(model%n_clusters_estimator);call model%fit(x);error stop 'empty box accepted'
 case('nested_none')
  allocate(settings%items(1));settings%items(1)%name='n_clusters__eps';settings%items(1)%value=param(1._dp)
  call set_search_params(model,settings);error stop 'unallocated nested model accepted'
 end select
 model%n_clusters_estimator=make_clusterer(spy,fit_predict=fit_spy,reset=reset_spy)
 if(guard=='short')model%n_clusters_estimator%fit_predict_function=>bad_labels
 call model%fit(csr_from_dense(x))
 if(guard=='short')error stop 'bad label length accepted'
 call require(.not.model%insufficient_subclusters_,'custom global estimator bypasses integer centroid shortage check')
 select type(s=>model%n_clusters_estimator%estimator)
 type is(spy_model)
  call require(s%calls==1.and.all(s%last_x==model%subcluster_centers_),'global model receives centroids and retains state')
 end select
 call model%partial_fit(x(:3,:));old=model%labels_;call model%partial_fit()
 call require(all(model%labels_==old),'global-only partial_fit preserves batch labels')
 select type(s=>model%n_clusters_estimator%estimator)
 type is(spy_model);call require(s%calls==3,'global estimator called on each partial update')
 end select
 call reset_search_clone(model)
 call require(.not.model%is_fitted().and.allocated(model%n_clusters_estimator),'clone clears outer CF state and keeps global constructor')
 select type(s=>model%n_clusters_estimator%estimator)
 type is(spy_model);call require(s%calls==0.and.s%offset==7.and..not.allocated(s%last_x),'clone resets global estimator state')
 end select
 ! The global estimator may itself be BIRCH; all nested objects must be reset.
 inner%threshold=.05_dp;inner%n_clusters=0
 model%n_clusters_estimator=make_clusterer(inner);call model%fit(x);labels=model%predict(x)
 call require(size(labels)==18,'nested BIRCH global fit_predict')
 call reset_search_clone(model)
 select type(s=>model%n_clusters_estimator%estimator)
 type is(birch);call require(.not.s%is_fitted(),'nested Birch constructor clone')
 end select
 agg%linkage='complete';agg%n_clusters=2
 allocate(settings%items(1));settings%items(1)%name='n_clusters';settings%items(1)%value=param(make_clusterer(agg))
 call set_search_params(model,settings)
 settings%items(1)%name='n_clusters__linkage';settings%items(1)%value=param('average');call set_search_params(model,settings)
 allocate(search%estimator,source=model);allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 search%param_grid(1)%axes(1)%name='n_clusters__n_clusters';search%param_grid(1)%axes(1)%values=[param(2),param(3)]
 search%scorer_func=>score;search%cv=3;call search%fit(x)
 call require(search%best_score_==-2._dp,'nested global estimator parameter search')
 settings%items(1)%name='n_clusters';settings%items(1)%value=param();call set_search_params(model,settings)
 call require(.not.allocated(model%n_clusters_estimator).and.model%n_clusters==0,'None clears global estimator')
 settings%items(1)%value=param(2);call set_search_params(model,settings)
 call require(.not.allocated(model%n_clusters_estimator).and.model%n_clusters==2,'integer clears global estimator')
 print *,'BIRCH global estimator, custom adapters, nested clones and searches PASS'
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
 function bad_labels(estimator,a)result(v)
  class(*),intent(inout)::estimator
  real(dp),intent(in)::a(:,:)
  integer,allocatable::v(:)
  allocate(v(size(a,1)-1));v=0
 end function
 real(dp)function score(model,a,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::a(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  v=-100
  select type(model)
  type is(birch)
   select type(global=>model%n_clusters_estimator%estimator)
   type is(agglomerative_clustering);v=-real(global%n_clusters_,dp)
   end select
  end select
 end function
end program
