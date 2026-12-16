! sklearn 1.6.1 Birch n_clusters estimator contract (BSD); adapters are MIT.
module sklearn_birch_estimators
 use sklearn_common,only:dp,require
 use sklearn_clusterer_box,only:clusterer_box,clusterer_fit_predict,clusterer_reset
 use sklearn_cluster,only:birch,kmeans,mini_batch_kmeans,bisecting_kmeans,dbscan,optics,hdbscan, &
  agglomerative_clustering,mean_shift,affinity_propagation,spectral_clustering
 use sklearn_search_adapters,only:reset_search_clone
 implicit none
 private
 public::make_clusterer,clusterer_box
contains
 function make_clusterer(estimator,fit_predict,reset)result(box)
  class(*),intent(in)::estimator
  procedure(clusterer_fit_predict),optional::fit_predict
  procedure(clusterer_reset),optional::reset
  type(clusterer_box)::box
  if(.not.present(fit_predict))call require(native_supported(estimator),'global clusterer needs a custom fit_predict adapter')
  if(.not.present(reset))call require(native_supported(estimator),'global clusterer needs a custom reset adapter')
  allocate(box%estimator,source=estimator)
  box%fit_predict_function=>native_fit_predict;box%reset_function=>native_reset
  if(present(fit_predict))box%fit_predict_function=>fit_predict
  if(present(reset))box%reset_function=>reset
  call box%validate()
 end function
 logical function native_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.true.
  select type(model)
  type is(kmeans)
  type is(mini_batch_kmeans)
  type is(bisecting_kmeans)
  type is(dbscan)
  type is(optics)
  type is(hdbscan)
  type is(agglomerative_clustering)
  type is(mean_shift)
  type is(affinity_propagation)
  type is(spectral_clustering)
  type is(birch)
  class default;ok=.false.
  end select
 end function
 recursive function native_fit_predict(model,x)result(labels)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:)
  integer,allocatable::labels(:)
  select type(model)
  type is(kmeans);labels=model%fit_predict(x)
  type is(mini_batch_kmeans);labels=model%fit_predict(x)
  type is(bisecting_kmeans);labels=model%fit_predict(x)
  type is(dbscan);labels=model%fit_predict(x)
  type is(optics);labels=model%fit_predict(x)
  type is(hdbscan);labels=model%fit_predict(x)
  type is(agglomerative_clustering);labels=model%fit_predict(x)
  type is(mean_shift);labels=model%fit_predict(x)
  type is(affinity_propagation);labels=model%fit_predict(x)
  type is(spectral_clustering);labels=model%fit_predict(x)
  type is(birch);labels=model%fit_predict(x)
  class default;call require(.false.,'global clusterer needs a custom fit_predict adapter')
  end select
 end function
 recursive subroutine native_reset(model)
  class(*),intent(inout)::model
  select type(model)
  type is(mean_shift)
   block
    type(mean_shift)::fresh
    fresh%bandwidth=model%bandwidth;fresh%max_iter=model%max_iter;fresh%min_bin_freq=model%min_bin_freq
    fresh%cluster_all=model%cluster_all;fresh%bin_seeding=model%bin_seeding;model=fresh
   end block
  type is(affinity_propagation)
   block
    type(affinity_propagation)::fresh
    fresh%damping=model%damping;fresh%preference=model%preference;fresh%max_iter=model%max_iter
    fresh%convergence_iter=model%convergence_iter;fresh%random_state=model%random_state;fresh%affinity=model%affinity
    if(allocated(model%preference_values))fresh%preference_values=model%preference_values
    model=fresh
   end block
  class default
   call reset_search_clone(model)
  end select
 end subroutine
end module
