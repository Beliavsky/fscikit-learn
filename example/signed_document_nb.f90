program signed_document_nb
  use sklearn,only:dp,multinomial_nb
  use sklearn_common,only:require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(multinomial_nb)::model,reference
  type(csr_matrix)::documents
  real(dp)::x(4,3),weights(4)
  integer::labels(4)
  x(1,:)=[2._dp,0._dp,1._dp];x(2,:)=[1._dp,0._dp,2._dp]
  x(3,:)=[0._dp,3._dp,0._dp];x(4,:)=[0._dp,2._dp,1._dp]
  labels=[-2,-2,7,7];weights=[1._dp,2._dp,.5_dp,1._dp]
  documents=csr_from_dense(x)
  call model%fit(documents,labels)
  ! Retract one previously counted document without refitting the other rows.
  call model%partial_fit(x(:1,:),labels(:1),sample_weight=[-1._dp])
  call reference%fit(x(2:,:),labels(2:))
  call require(all(model%feature_count_==reference%feature_count_),'document retraction counts')
  call require(maxval(abs(model%predict_proba(documents)-reference%predict_proba(x)))<1.e-13_dp, &
    'document retraction predictions')
  print *,'Remaining weighted class counts:',model%class_count_
  print *,'Weighted training accuracy:',model%score(documents,labels,sample_weight=weights)
  print *,'Signed document retraction and weighted NB scoring: PASS'
end program
