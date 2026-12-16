program test_hdbscan_metrics
 use sklearn_common,only:dp,require
 use sklearn_hdbscan,only:hdbscan
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_parameter_space,only:parameter_set,param
 use sklearn_search_adapters,only:set_search_params,reset_search_clone,search_pairwise
 use sklearn_search,only:grid_search_cv,randomized_search_cv
 use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
 implicit none
 type(hdbscan)::model,empty
 type(csr_matrix)::sparse
 type(parameter_set)::settings
 type(grid_search_cv)::grid
 type(randomized_search_cv)::random
 real(dp)::x(24,2)
 integer::i
 character(32)::guard
 do i=1,24;x(i,:)=[real((i-1)/12,dp)*6+real(mod(i-1,12),dp)/100,real(mod(i-1,12),dp)/200];end do
 model%metric='seuclidean';model%metric_params%v=[1._dp,4._dp];model%min_cluster_size=3;model%min_samples=3;model%store_centers='both'
 call get_command_argument(1,guard)
 select case(guard)
 case('variance');model%metric_params%v=[1._dp];call model%fit(x);error stop 'bad variance accepted'
 case('callback_keywords');model%metric_function=>distance;call model%fit(x);error stop 'callback keywords accepted'
 case('store_none_string')
  allocate(settings%items(1));settings%items(1)%name='store_centers';settings%items(1)%value=param('none')
  call set_search_params(model,settings);error stop 'string none interpreted as None'
 case('sample_zero')
  allocate(settings%items(1));settings%items(1)%name='min_samples';settings%items(1)%value=param(0)
  call set_search_params(model,settings);error stop 'zero interpreted as None'
 end select
 call model%fit(x)
 call require(model%n_clusters_==2.and.size(model%medoids_,1)==2,'SEuclidean HDBSCAN clusters and medoids')
 call reset_search_clone(model)
 call require(allocated(model%metric_params%v).and..not.allocated(model%labels_),'HDBSCAN clone keeps parameters and clears graph')
 model=empty;model%metric='precomputed';model%metric_function=>positive;model%min_cluster_size=3;model%min_samples=1;model%store_centers='both'
 call require(.not.search_pairwise(model),'HDBSCAN callback overrides precomputed tag')
 call model%fit(x);call require(all(abs(model%core_distances_-1._dp)<1.e-14_dp),'callable nonzero diagonal is preserved')
 call reset_search_clone(model);call require(associated(model%metric_function).and..not.allocated(model%labels_),'clone keeps callable')
 model%metric_function=>distance;model%store_centers='none';model%min_samples=3
 sparse=csr_from_dense(x);call model%fit(sparse)
 call require(model%n_clusters_==2,'CSR HDBSCAN callable feature distances')
 nullify(model%metric_function);model%metric='haversine';call model%fit(sparse)
 call require(model%n_features_in_==2.and.size(model%labels_)==24,'CSR Haversine routes through the public pairwise dispatcher')
 allocate(settings%items(1));settings%items(1)%name='metric';settings%items(1)%value=param('euclidean')
 call set_search_params(model,settings);call require(.not.associated(model%metric_function),'named HDBSCAN metric clears callback')
 settings%items(1)%value=param(distance);call set_search_params(model,settings)
 model%metric='precomputed'
 allocate(grid%estimator,source=model);allocate(grid%param_grid(1));allocate(grid%param_grid(1)%axes(1))
 grid%param_grid(1)%axes(1)%name='min_cluster_size';grid%param_grid(1)%axes(1)%values=[param(3),param(40)]
 grid%cv=3;grid%scorer_func=>score;call grid%fit(x)
 call require(grid%best_index_==1,'HDBSCAN custom-scored callback grid search')
 allocate(random%estimator,source=model);random%param_grid=grid%param_grid;random%n_iter=2;random%cv=3;random%scorer_func=>score
 call random%fit(x);call require(random%best_score_==grid%best_score_,'randomized HDBSCAN search')
 print *,'HDBSCAN metrics, callable CSR, centers, clones and searches PASS'
contains
 function distance(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  real(dp)::v,d
  integer::j
  v=0
  do j=1,size(a);d=a(j)-b(j);v=v+d*d;end do
  v=sqrt(v)
 end function
 function positive(a,b)result(v)
  real(dp),intent(in)::a(:),b(:)
  real(dp)::v
  v=1+distance(a,b)
 end function
 function score(model,x,yr,yi)result(v)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),optional,intent(in)::yr(:)
  integer,optional,intent(in)::yi(:)
  real(dp)::v
  v=0
  select type(model)
  type is(hdbscan);v=real(count(model%labels_>=0),dp)
  end select
 end function
end program
