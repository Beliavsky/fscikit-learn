program sparse_radius_neighbors
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_neighbors,only:radius_neighbors_regressor,radius_neighbors_classifier
  implicit none
  type(radius_neighbors_regressor)::regressor
  type(radius_neighbors_classifier)::classifier
  type(csr_matrix)::features,queries
  real(dp)::x(4,2),q(3,2),targets(4)
  real(dp),allocatable::prediction(:),probabilities(:,:)
  integer::labels(4),i

  x(:,1)=[0._dp,1._dp,2._dp,4._dp];x(:,2)=0
  q(:,1)=[.25_dp,3._dp,20._dp];q(:,2)=0
  targets=10*x(:,1);labels=[-7,-7,11,11]
  features=csr_from_dense(x);queries=csr_from_dense(q)

  regressor%radius=1;regressor%weights='distance'
  call regressor%fit(features,targets)
  prediction=regressor%predict(queries)
  print *,'Radius regression (NaN means no neighbors):',prediction

  classifier%radius=1;classifier%weights='distance'
  classifier%outlier_mode='most_frequent'
  call classifier%fit(features,labels)
  print *,'Classes:',classifier%classes_
  print *,'Labels (empty neighborhoods use the most-frequent class):',classifier%predict(queries)
  probabilities=classifier%predict_proba(queries)
  do i=1,size(probabilities,1)
    print *,'Class probabilities:',probabilities(i,:)
  end do
end program
