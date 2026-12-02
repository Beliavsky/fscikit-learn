program test_sparse_knn
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_neighbors,only:kneighbors_regressor,kneighbors_classifier,neighbor_probability,kneighbors_graph
  implicit none
  type(kneighbors_regressor)::reg,saved
  type(kneighbors_classifier)::clf
  type(csr_matrix)::x,q,graph
  type(neighbor_probability),allocatable::prob(:)
  real(dp)::a(4,1),b(3,1),y(4,2),wanted(3,2),duplicates(3,3)
  real(dp),allocatable::pred(:,:),vector(:)
  integer::cy(4,2),expected(3,2)
  integer,allocatable::labels(:,:)
  a(:,1)=[0._dp,1._dp,2._dp,4._dp];b(:,1)=[0._dp,.5_dp,3._dp]
  y(:,1)=10*a(:,1);y(:,2)=4-a(:,1)
  wanted(:,1)=[0._dp,5._dp,30._dp];wanted(:,2)=[4._dp,3.5_dp,1._dp]
  cy(:,1)=[0,0,1,1];cy(:,2)=[-7,4,4,11]
  expected(:,1)=[0,0,1];expected(:,2)=[-7,-7,4]
  x=csr_from_dense(a);q=csr_from_dense(b)
  reg%n_neighbors=2;reg%weights='distance';call reg%fit(x,y)
  pred=reg%predict_matrix(q)
  call require(maxval(abs(pred-wanted))<1.e-13_dp,'analytic CSR KNN joint regression')
  call require(maxval(abs(reg%predict_matrix(b)-wanted))<1.e-13_dp,'dense query after sparse KNN fit')
  call require(abs(reg%score(q,wanted)-1)<1.e-14_dp,'CSR KNN joint R2')
  pred=reg%predict_matrix()
  call require(abs(pred(1,1)-40._dp/3)<1.e-13_dp,'sparse KNN omitted query excludes self')
  saved=reg;call reg%fit(x,y(:,1));vector=reg%predict(q)
  call require(maxval(abs(vector-wanted(:,1)))<1.e-13_dp,'CSR vector target refit')
  call require(saved%matrix_target_,'KNN assignment preserves independent target shape')
  graph=kneighbors_graph(reg,2,mode='distance',metric='minkowski',p=2._dp)
  call require(graph%n_rows==4.and.size(graph%data)==8,'functional graph of sparse-fitted KNN')
  clf%n_neighbors=2;clf%weights='distance';call clf%fit(x,cy)
  labels=clf%predict_matrix(q)
  call require(all(labels==expected),'analytic CSR KNN multioutput labels')
  prob=clf%predict_proba_multioutput(q)
  call require(size(prob(1)%classes)==2.and.size(prob(2)%classes)==3,'CSR KNN ragged class metadata')
  call require(all(prob(2)%classes==[-7,4,11]),'CSR KNN sorted labels')
  call require(maxval(abs(prob(2)%values(2,:)-[.5_dp,.5_dp,0._dp]))<1.e-14_dp,'distance-weighted CSR probabilities')
  call require(all(clf%predict_matrix(b)==expected),'dense query after sparse classification fit')
  ! Source accuracy rejects multiclass-multioutput scoring. Check vector score.
  call clf%fit(x,cy(:,1))
  call require(clf%score(q,expected(:,1))==1,'CSR KNN vector accuracy')
  call reg%fit(a,y);pred=reg%predict_matrix(q)
  call require(maxval(abs(pred-wanted))<1.e-13_dp,'CSR query after dense KNN refit')
  call require(all(x%to_dense()==a),'sparse KNN preserves input storage values')
  ! Mixed Euclidean reduction must preserve the exact-zero duplicate vote.
  duplicates(1,:)=[.1257302210933933_dp,-.1321048632913019_dp,.6404226504432821_dp]
  duplicates(2,:)=duplicates(1,:);duplicates(3,:)=0
  q=csr_from_dense(duplicates(:1,:))
  clf%n_neighbors=3;call clf%fit(duplicates,[-7,4,11])
  labels=clf%predict_matrix(q)
  call require(labels(1,1)==-7,'mixed CSR exact-zero duplicate class tie')
  prob=clf%predict_proba_multioutput(q)
  call require(all(prob(1)%values(1,:)==[.5_dp,.5_dp,0._dp]),'mixed CSR zero-distance probabilities')
  print *,'CSR K-neighbor regression and classification: PASS'
end program
