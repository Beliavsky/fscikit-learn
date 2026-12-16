! Internal fit/fit_predict bridges for transductive sklearn clusterers (MIT).
! Pipeline contracts follow sklearn 1.6.1 pipeline.py; BSD notices retained.
module sklearn_transductive_composition
 use sklearn_cluster,only:dbscan,optics,hdbscan,agglomerative_clustering,feature_agglomeration,spectral_clustering,mean_shift,affinity_propagation
 use sklearn_common,only:dp,require
 use sklearn_feature_storage,only:composition_matrix
 implicit none
 private
 public::transductive_supported,transductive_fitted,transductive_features
 public::fit_transductive_storage,reset_transductive_fit
contains
 logical function transductive_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(affinity_propagation);ok=.true.
  type is(mean_shift);ok=.true.
  type is(dbscan);ok=.true.
  type is(optics);ok=.true.
  type is(hdbscan);ok=.true.
  type is(agglomerative_clustering);ok=.true.
  type is(spectral_clustering);ok=.true.
  end select
 end function
 logical function transductive_fitted(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(affinity_propagation);ok=allocated(model%labels_)
  type is(mean_shift);ok=allocated(model%labels_)
  type is(dbscan);ok=allocated(model%labels_)
  type is(optics);ok=allocated(model%labels_)
  type is(hdbscan);ok=allocated(model%labels_)
  type is(agglomerative_clustering);ok=allocated(model%labels_)
  type is(spectral_clustering);ok=allocated(model%labels_)
  end select
 end function
 integer function transductive_features(model)result(n)
  class(*),intent(in)::model
  n=0
  select type(model)
  type is(affinity_propagation);n=model%n_features_in_
  type is(mean_shift);n=model%n_features_in_
  type is(dbscan);n=model%n_features_in_
  type is(optics);n=model%n_features_in_
  type is(hdbscan);n=model%n_features_in_
  type is(agglomerative_clustering);n=model%n_features_in_
  type is(spectral_clustering);n=model%n_features_in_
  end select
 end function
 subroutine reset_transductive_fit(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(affinity_propagation)
   block
    type(affinity_propagation)::fresh
    fresh%damping=model%damping;fresh%preference=model%preference;fresh%max_iter=model%max_iter
    fresh%convergence_iter=model%convergence_iter;fresh%random_state=model%random_state;fresh%affinity=model%affinity
    if(allocated(model%preference_values))fresh%preference_values=model%preference_values
    model=fresh
   end block
  type is(mean_shift)
   block
    type(mean_shift)::fresh
    fresh%bandwidth=model%bandwidth;fresh%max_iter=model%max_iter;fresh%min_bin_freq=model%min_bin_freq
    fresh%cluster_all=model%cluster_all;fresh%bin_seeding=model%bin_seeding
    if(allocated(model%seeds))fresh%seeds=model%seeds
    model=fresh
   end block
  type is(dbscan)
   block
    type(dbscan)::fresh
    fresh%eps=model%eps
    fresh%min_samples=model%min_samples
    fresh%leaf_size=model%leaf_size
    fresh%p=model%p;fresh%p_none=model%p_none
    fresh%metric_params=model%metric_params;fresh%metric_function=>model%metric_function
    fresh%metric=model%metric
    fresh%algorithm=model%algorithm
    model=fresh
   end block
  type is(optics)
   block
    type(optics)::fresh
    fresh%min_samples=model%min_samples
    fresh%min_cluster_size=model%min_cluster_size
    fresh%min_samples_fraction=model%min_samples_fraction
    fresh%min_cluster_fraction=model%min_cluster_fraction
    fresh%max_eps=model%max_eps
    fresh%eps=model%eps
    fresh%xi=model%xi
    fresh%metric_params=model%metric_params;fresh%metric_function=>model%metric_function
    fresh%algorithm=model%algorithm;fresh%leaf_size=model%leaf_size
    fresh%p=model%p
    fresh%metric=model%metric
    fresh%cluster_method=model%cluster_method
    fresh%predecessor_correction=model%predecessor_correction
    fresh%working_memory=model%working_memory
    model=fresh
   end block
  type is(hdbscan)
   block
    type(hdbscan)::fresh
    fresh%min_cluster_size=model%min_cluster_size
    fresh%min_samples=model%min_samples
    fresh%max_cluster_size=model%max_cluster_size
    fresh%alpha=model%alpha
    fresh%cluster_selection_epsilon=model%cluster_selection_epsilon
    fresh%metric_params=model%metric_params;fresh%metric_function=>model%metric_function
    fresh%p=model%p
    fresh%max_distance=model%max_distance
    fresh%metric=model%metric
    fresh%cluster_selection_method=model%cluster_selection_method
    fresh%store_centers=model%store_centers
    fresh%allow_single_cluster=model%allow_single_cluster
    model=fresh
   end block
  type is(agglomerative_clustering)
   block
    type(agglomerative_clustering)::fresh
    fresh%metric_function=>model%metric_function;fresh%metric_matrix_function=>model%metric_matrix_function
    fresh%connectivity_function=>model%connectivity_function
    fresh%n_clusters=model%n_clusters
    fresh%linkage=model%linkage
    fresh%compute_full_tree=model%compute_full_tree
    fresh%metric=model%metric
    fresh%compute_distances=model%compute_distances
    if(allocated(model%distance_threshold))fresh%distance_threshold=model%distance_threshold
    if(allocated(model%connectivity))fresh%connectivity=model%connectivity
    if(allocated(model%connectivity_mask))fresh%connectivity_mask=model%connectivity_mask
    if(allocated(model%connectivity_csr))fresh%connectivity_csr=model%connectivity_csr
    model=fresh
   end block
  type is(feature_agglomeration)
   block
    type(feature_agglomeration)::fresh
    fresh%metric_function=>model%metric_function;fresh%metric_matrix_function=>model%metric_matrix_function
    fresh%connectivity_function=>model%connectivity_function
    fresh%n_clusters=model%n_clusters;fresh%linkage=model%linkage;fresh%metric=model%metric
    fresh%compute_full_tree=model%compute_full_tree;fresh%compute_distances=model%compute_distances
    fresh%pooling_func=model%pooling_func;fresh%pooling_function=>model%pooling_function
    if(allocated(model%distance_threshold))fresh%distance_threshold=model%distance_threshold
    if(allocated(model%connectivity))fresh%connectivity=model%connectivity
    if(allocated(model%connectivity_mask))fresh%connectivity_mask=model%connectivity_mask
    if(allocated(model%connectivity_csr))fresh%connectivity_csr=model%connectivity_csr
    model=fresh
   end block
  type is(spectral_clustering)
   block
    type(spectral_clustering)::fresh
    fresh%n_clusters=model%n_clusters
    fresh%n_neighbors=model%n_neighbors
    fresh%n_init=model%n_init
    fresh%random_state=model%random_state
    fresh%n_components=model%n_components
    fresh%gamma=model%gamma
    fresh%degree=model%degree
    fresh%coef0=model%coef0
    fresh%affinity=model%affinity
    fresh%affinity_function=>model%affinity_function
    fresh%assign_labels=model%assign_labels
    fresh%eigen_tol=model%eigen_tol
    fresh%eigen_solver=model%eigen_solver
    model=fresh
   end block
  class default;handled=.false.
  end select
 end subroutine
 subroutine fit_transductive_storage(model,x,sample_weight,training_labels)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  real(dp),optional,intent(in)::sample_weight(:)
  integer,allocatable,optional,intent(out)::training_labels(:)
  select type(model)
  type is(affinity_propagation)
   call require(.not.present(sample_weight),'AffinityPropagation fit does not accept sample_weight')
   if(allocated(x%dense))then
    if(present(training_labels))then
     training_labels=model%fit_predict(x%dense)
    else
     call model%fit(x%dense)
    end if
   else
    if(present(training_labels))then
     training_labels=model%fit_predict(x%sparse)
    else
     call model%fit(x%sparse)
    end if
   end if
  type is(mean_shift)
   call require(.not.present(sample_weight),'MeanShift fit does not accept sample_weight')
   call require(allocated(x%dense),'MeanShift requires dense feature input')
   if(present(training_labels))then
    training_labels=model%fit_predict(x%dense)
   else
    call model%fit(x%dense)
   end if
  type is(dbscan)
   if(allocated(x%dense))then
    if(present(training_labels))then
     training_labels=model%fit_predict(x%dense,sample_weight)
    else
     call model%fit(x%dense,sample_weight)
    end if
   else
    if(present(training_labels))then
     training_labels=model%fit_predict(x%sparse,sample_weight)
    else
     call model%fit(x%sparse,sample_weight)
    end if
   end if
  type is(optics)
   call require(.not.present(sample_weight),'optics fit does not accept sample_weight')
   if(allocated(x%dense))then
    if(present(training_labels))then
     training_labels=model%fit_predict(x%dense)
    else
     call model%fit(x%dense)
    end if
   else
    if(present(training_labels))then
     training_labels=model%fit_predict(x%sparse)
    else
     call model%fit(x%sparse)
    end if
   end if
  type is(hdbscan)
   call require(.not.present(sample_weight),'hdbscan fit does not accept sample_weight')
   if(allocated(x%dense))then
    if(present(training_labels))then
     training_labels=model%fit_predict(x%dense)
    else
     call model%fit(x%dense)
    end if
   else
    if(present(training_labels))then
     training_labels=model%fit_predict(x%sparse)
    else
     call model%fit(x%sparse)
    end if
   end if
  type is(agglomerative_clustering)
   call require(.not.present(sample_weight),'agglomerative_clustering fit does not accept sample_weight')
   call require(allocated(x%dense),'AgglomerativeClustering requires dense feature input')
    if(present(training_labels))then
     training_labels=model%fit_predict(x%dense)
    else
     call model%fit(x%dense)
    end if
  type is(spectral_clustering)
   call require(.not.present(sample_weight),'spectral_clustering fit does not accept sample_weight')
   if(allocated(x%dense))then
    if(present(training_labels))then
     training_labels=model%fit_predict(x%dense)
    else
     call model%fit(x%dense)
    end if
   else
    if(present(training_labels))then
     training_labels=model%fit_predict(x%sparse)
    else
     call model%fit(x%sparse)
    end if
   end if
  class default;call require(.false.,'unsupported transductive clustering fit')
  end select
 end subroutine
end module
