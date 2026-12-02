program sparse_knn
  use sklearn,only:dp,csr_matrix,csr_from_dense,kneighbors_classifier,kneighbors_regressor
  implicit none
  type(csr_matrix)::features,queries
  type(kneighbors_classifier)::classifier
  type(kneighbors_regressor)::regressor
  real(dp)::x(4,2),q(2,2),targets(4)
  real(dp),allocatable::probabilities(:,:),predictions(:)
  integer::labels(4),i

  x(:,1)=[0._dp,1._dp,3._dp,4._dp];x(:,2)=0
  q(:,1)=[.25_dp,3.75_dp];q(:,2)=0
  labels=[-7,-7,11,11];targets=10*x(:,1)
  features=csr_from_dense(x);queries=csr_from_dense(q)

  classifier%n_neighbors=2;classifier%weights='distance'
  call classifier%fit(features,labels)
  print *,'Classes:',classifier%classes_
  print *,'Predicted labels:',classifier%predict(queries)
  probabilities=classifier%predict_proba(queries)
  do i=1,size(q,1)
    print *,'Class probabilities:',probabilities(i,:)
  end do

  regressor%n_neighbors=2;regressor%weights='distance'
  call regressor%fit(features,targets)
  predictions=regressor%predict(queries)
  print *,'Regression predictions:',predictions
  print *,'Dense queries after CSR fitting:',regressor%predict(q)
end program
