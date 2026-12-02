program test_sparse_neighbor_frozen_metadata
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_neighbors,only:kneighbors_regressor,kneighbors_classifier
  use sklearn_frozen,only:frozen_estimator,frozen_model_features
  implicit none
  type(kneighbors_regressor),target::regressor
  type(kneighbors_classifier),target::classifier
  type(frozen_estimator),target::regression_view
  type(frozen_estimator)::classification_view,nested
  type(csr_matrix)::features
  real(dp)::x(4,2),wide(4,3),targets(4),joint(4,2),distances(4,4)
  real(dp),allocatable::prediction(:)
  integer::labels(4),i

  x(:,1)=[0._dp,1._dp,3._dp,8._dp];x(:,2)=0
  wide(:,:2)=x;wide(:,3)=1
  targets=[2._dp,4._dp,6._dp,8._dp];labels=[-7,-7,11,11]
  joint(:,1)=targets;joint(:,2)=-targets
  features=csr_from_dense(x)
  call regression_view%set_params(regressor)
  call classification_view%set_params(classifier)
  call nested%set_params(regression_view)
  call require(regression_view%bridge_features()==0,'unfitted KNN feature metadata')
  call require(classification_view%bridge_features()==0,'unfitted KNN class metadata')
  regressor%n_neighbors=1;classifier%n_neighbors=1
  call regressor%fit(features,targets)
  call classifier%fit(features,labels)
  call require(.not.allocated(regressor%search_%x_),'regressor uses sparse fitted storage')
  call require(.not.allocated(classifier%search_%x_),'classifier uses sparse fitted storage')
  call require(regression_view%is_fitted().and.classification_view%is_fitted(),'CSR fitted state')
  call require(regression_view%bridge_features()==2,'CSR frozen regression feature metadata')
  call require(classification_view%bridge_features()==2,'CSR frozen classifier feature metadata')
  call require(nested%bridge_features()==2,'nested frozen CSR metadata')
  prediction=regression_view%predict(x(:2,:))
  call require(all(prediction==targets(:2)),'CSR frozen regression delegates dense query')
  call require(all(classification_view%predict_class(x(:2,:))==labels(:2)), &
    'CSR frozen classifier delegates dense query')
  call regression_view%fit()
  call require(regression_view%bridge_features()==2,'frozen fit preserves CSR metadata')
  call regressor%fit(wide,targets);call classifier%fit(wide,labels)
  call require(regression_view%bridge_features()==3,'borrowed dense regression refit metadata')
  call require(classification_view%bridge_features()==3,'borrowed dense classifier refit metadata')
  call require(nested%bridge_features()==3,'nested frozen follows feature count refit')
  call regressor%fit(features,joint)
  call classifier%fit(features,reshape([labels,labels],[4,2]))
  call require(frozen_model_features(regressor)==2,'joint CSR regression metadata')
  call require(frozen_model_features(classifier)==2,'joint CSR classification metadata')
  do i=1,4
    distances(i,:)=abs(x(i,1)-x(:,1))
  end do
  regressor%metric='precomputed';classifier%metric='precomputed'
  features=csr_from_dense(distances)
  call regressor%fit(features,targets);call classifier%fit(features,labels)
  call require(regression_view%bridge_features()==4,'CSR precomputed regression metadata')
  call require(classification_view%bridge_features()==4,'CSR precomputed classifier metadata')
  print *,'CSR KNN frozen feature metadata, live refits, joint targets and precomputed fits passed'
end program
