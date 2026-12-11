program test_calibration_plans
  use sklearn,only:dp,calibrated_classifier_cv,gaussian_nb,multinomial_nb,logistic_regression,kneighbors_classifier,kfold,csr_matrix,csr_from_dense
  use sklearn_resampling,only:index_split
  use sklearn_common,only:require
  implicit none
  type(calibrated_classifier_cv)::model,explicit,copy
  type(gaussian_nb)::base
  type(multinomial_nb)::nb
  type(logistic_regression)::lr
  type(kneighbors_classifier)::knn
  type(kfold)::splitter
  type(csr_matrix)::a
  real(dp)::x(36,4),w(36),distances(36,36),query(7,36)
  real(dp),allocatable::p(:,:),q(:,:)
  integer::y(36),ids(36),i,j
  character(32)::mode
  ids=[(i,i=1,36)]
  do i=1,36
    select case(mod(i-1,3))
    case(0);y(i)=-7
    case(1);y(i)=4
    case(2);y(i)=11
    end select
    do j=1,4;x(i,j)=1.5_dp+abs(sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp));enddo
  enddo
  w=[(1+mod(i,5)*.2_dp,i=1,36)];a=csr_from_dense(x)
  splitter%n_splits=3;model%cv_splits=splitter%split(36)
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('empty_plan');deallocate(model%cv_splits);allocate(model%cv_splits(0));call model%fit(x,y,base);error stop 'empty calibration plan accepted'
  case('unallocated');deallocate(model%cv_splits(1)%test);call model%fit(x,y,base);error stop 'unallocated calibration indices accepted'
  case('empty_fold');model%cv_splits(1)%train=ids(:0);call model%fit(x,y,base);error stop 'empty calibration fold accepted'
  case('index');model%cv_splits(1)%test(1)=0;call model%fit(x,y,base);error stop 'out-of-range calibration index accepted'
  case('partition');model%ensemble=.false.;model%cv_splits=model%cv_splits([1,1]);call model%fit(x,y,base);error stop 'nonpartition OOF accepted'
  case('margin')
    deallocate(model%cv_splits);allocate(model%cv_splits(2));model%ensemble=.false.
    model%cv_splits(1)%train=pack(ids,y/=-7);model%cv_splits(1)%test=pack(ids,y==-7)
    model%cv_splits(2)%train=ids;model%cv_splits(2)%test=pack(ids,y/=-7)
    call model%fit(x,y,lr);error stop 'missing-class OOF margins accepted'
  end select
  model%cv=0;call model%fit(x,y,base,w);p=model%predict_proba(x)
  call require(size(model%cv_splits_)==3.and.all(model%fold_id_>0),'owned explicit calibration partition')
  explicit=model;call explicit%fit(a,y,nb,w);q=explicit%predict_proba(a)
  call require(size(q,2)==3.and.maxval(abs(sum(q,dim=2)-1))<1.e-13_dp,'sparse explicit calibration plan')
  copy=model;copy%cv_splits(1)%test(1)=36
  call require(model%cv_splits(1)%test(1)/=36,'plan clone ownership')
  model%cv_splits=model%cv_splits([3,1,3,2]);call model%fit(x,y,base,w)
  call require(size(model%calibrated_classifiers_)==4.and.all(model%fold_id_==0),'repeated ensemble test folds')
  deallocate(model%cv_splits);allocate(model%cv_splits(2))
  model%cv_splits(1)%train=pack(ids,y/=-7);model%cv_splits(1)%test=ids
  model%cv_splits(2)%train=ids;model%cv_splits(2)%test=ids
  call model%fit(x,y,base,w)
  call require(all(model%calibrated_classifiers_(1)%class_indices_==[2]),'Source binary-response/global-class mapping')
  p=model%predict_proba(x);call require(maxval(abs(sum(p,dim=2)-1))<1.e-13_dp,'missing-class ensemble probabilities')
  model%ensemble=.false.
  model%cv_splits(1)%test=pack(ids,y==-7)
  model%cv_splits(2)%train=pack(ids,y==-7);model%cv_splits(2)%test=pack(ids,y/=-7)
  call model%fit(x,y,base,w);p=model%predict_proba(x)
  call require(size(model%calibrated_classifiers_(1)%calibrators_)==3,'OOF class probability expansion')
  call require(maxval(abs(sum(p,dim=2)-1))<1.e-13_dp,'missing-class OOF probabilities')
  call require(.not.allocated(base%classes_),'calibration plans leave caller estimator unfitted')
  model=calibrated_classifier_cv();model%ensemble=.false.;model%cv_splits=splitter%split(36)
  do i=1,3
    model%cv_splits(i)%train=[model%cv_splits(i)%train,model%cv_splits(i)%train(:3)]
  enddo
  do i=1,36
    do j=1,36;distances(i,j)=sqrt(sum((x(i,:)-x(j,:))**2));enddo
  enddo
  do i=1,7
    do j=1,36;query(i,j)=sqrt(sum((x(i,:)+.03_dp-x(j,:))**2));enddo
  enddo
  knn%n_neighbors=3;knn%metric='precomputed';knn%weights='distance'
  explicit=model;call model%fit(distances,y,knn,w);call explicit%fit(csr_from_dense(distances),y,knn,w)
  p=model%predict_proba(query);q=explicit%predict_proba(csr_from_dense(query))
  call require(maxval(abs(p-q))<3.e-6_dp,'sparse pairwise column gathering preserves repeated training rows')
  print *,'Calibration explicit plans: PASS'
end program
