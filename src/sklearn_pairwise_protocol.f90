! Typed Source input-tag dispatch (MIT); sklearn 1.6.1 input_tags.pairwise.
module sklearn_pairwise_protocol
 use sklearn_transformer_protocol,only:dense_transformer
 use sklearn_svm,only:svc,nu_svc,svr,nu_svr,one_class_svm
 use sklearn_cluster,only:agglomerative_clustering,affinity_propagation,spectral_clustering
 use sklearn_hdbscan,only:hdbscan
 use sklearn_optics,only:optics
 use sklearn_dbscan,only:dbscan
 use sklearn_kernel_ridge,only:kernel_ridge
 use sklearn_mds,only:mds
 use sklearn_spectral,only:spectral_embedding
 use sklearn_tsne,only:tsne
 use sklearn_decomposition,only:kernel_pca
 use sklearn_neighbors,only:local_outlier_factor,kneighbors_classifier,kneighbors_regressor,radius_neighbors_classifier,radius_neighbors_regressor
 use sklearn_neighbor_graph,only:kneighbors_transformer,radius_neighbors_transformer
 implicit none
 private
 public::component_pairwise
contains
 recursive logical function component_pairwise(model)result(value)
  class(*),intent(in)::model
  value=.false.
  select type(model)
  class is(dense_transformer);value=model%bridge_pairwise()
  type is(svc);value=model%kernel=='precomputed'
  type is(nu_svc);value=model%kernel=='precomputed'
  type is(svr);value=model%kernel=='precomputed'
  type is(nu_svr);value=model%kernel=='precomputed'
  type is(one_class_svm);value=model%kernel=='precomputed'
  type is(local_outlier_factor);value=model%metric=='precomputed'.and..not.allocated(model%metric_object)
  type is(spectral_clustering);value=.not.associated(model%affinity_function).and.any(model%affinity==[character(32)::'precomputed','precomputed_nearest_neighbors'])
  type is(affinity_propagation);value=model%affinity=='precomputed'
  type is(agglomerative_clustering);value=model%metric=='precomputed'.and..not.associated(model%metric_function).and..not.associated(model%metric_matrix_function)
  type is(hdbscan);value=model%metric=='precomputed'.and..not.associated(model%metric_function)
  type is(optics);value=model%metric=='precomputed'.and..not.associated(model%metric_function)
  type is(dbscan);value=model%metric=='precomputed'.and..not.associated(model%metric_function)
  type is(kernel_ridge);value=model%kernel=='precomputed'
  type is(kernel_pca);value=model%kernel=='precomputed'
  type is(mds);value=model%dissimilarity=='precomputed'
  type is(spectral_embedding);value=.not.associated(model%affinity_function).and.any(model%affinity==[character(32)::'precomputed','precomputed_nearest_neighbors'])
  type is(tsne);value=model%metric=='precomputed'.and..not.associated(model%metric_function)
  type is(kneighbors_classifier);value=model%metric=='precomputed'.and..not.allocated(model%metric_object)
  type is(kneighbors_regressor);value=model%metric=='precomputed'.and..not.allocated(model%metric_object)
  type is(radius_neighbors_classifier);value=model%metric=='precomputed'.and..not.allocated(model%metric_object)
  type is(radius_neighbors_regressor);value=model%metric=='precomputed'.and..not.allocated(model%metric_object)
  type is(kneighbors_transformer);value=model%bridge_pairwise()
  type is(radius_neighbors_transformer);value=model%bridge_pairwise()
  end select
 end function
end module
