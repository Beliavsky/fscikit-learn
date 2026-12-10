program test_self_training_sparse
  use sklearn,only:dp,self_training_classifier,kneighbors_classifier,logistic_regression,multinomial_nb,gaussian_nb
  use sklearn_common,only:require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_csc,only:csc_matrix,csc_from_csr
  use sklearn_ridge_classification,only:ridge_classifier
  implicit none
  type(self_training_classifier)::model,dense,copy
  type(kneighbors_classifier)::knn
  type(logistic_regression)::lr
  type(multinomial_nb)::nb
  type(ridge_classifier)::ridge
  type(csr_matrix)::a,q,wide,wquery
  type(csc_matrix)::c,cq
  real(dp)::x(8,1),z(4,1),weights(4)=[1._dp,2._dp,3._dp,4._dp]
  real(dp),allocatable::p(:,:),v(:,:),lp(:,:),saved(:)
  integer::y(8)=[4,4,-1,-1,-1,-1,9,9],truth(4)=[9,4,9,9],i
  integer,allocatable::wy(:),ptr(:),cols(:)
  character(32)::mode
  x(:,1)=[-4._dp,-3._dp,-2._dp,-1._dp,1._dp,2._dp,3._dp,4._dp]
  z(:,1)=[-5._dp,-1._dp,1._dp,5._dp]
  a=csr_from_dense(x);q=csr_from_dense(z);c=csc_from_csr(a);cq=csc_from_csr(q);saved=a%data
  knn%n_neighbors=1
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('dense_base')
    call model%fit(a,y,gaussian_nb())
    error stop 'unsupported sparse base accepted'
  case('unfitted')
    p=model%predict_proba(q)
    error stop 'unfitted sparse query accepted'
  case('bad_csr')
    a%indptr(1)=0;call model%fit(a,y,knn)
    error stop 'invalid sparse input accepted'
  case('missing_probability')
    call model%fit(a,y,ridge)
    error stop 'missing sparse probability accepted'
  case('wrong_features','missing_log','missing_decision')
    call model%fit(a,y,knn)
    select case(trim(mode))
    case('wrong_features');q%n_cols=2;p=model%predict_proba(q)
    case('missing_log');p=model%predict_log_proba(q)
    case('missing_decision');p=model%decision_function(q)
    end select
    error stop 'invalid sparse query accepted'
  end select
  call model%fit(a,y,knn)
  call require(model%n_iter_==1.and.model%termination_condition_=='all_labeled','CSR threshold termination')
  call require(all(model%transduction_==[4,4,4,4,9,9,9,9]),'CSR analytic transduction')
  call require(all(model%labeled_iter_==[0,0,1,1,1,1,0,0]),'CSR label history')
  call require(all(model%predict(q)==[4,4,9,9]),'CSR prediction')
  call require(all(model%predict(cq)==model%predict(z)),'mixed query storage')
  p=model%predict_proba(q);v=model%predict_proba(cq)
  call require(all(p==v).and.count(p==0)==4,'CSR/CSC probabilities with exact zeros')
  call require(abs(model%score(q,truth,weights)-.9_dp)<1.e-15_dp,'CSR weighted score')
  call require(abs(model%score(cq,truth,weights)-.9_dp)<1.e-15_dp,'CSC weighted score')
  call require(abs(model%score(z,truth,weights)-.9_dp)<1.e-15_dp,'dense weighted score')
  call require(all(a%data==saved).and..not.allocated(knn%classes_),'sparse input and base preserved')
  copy=model
  call model%fit(c,y,knn)
  call require(all(model%transduction_==copy%transduction_),'CSC fitting equivalence')
  model%criterion='k_best';model%k_best=1;model%max_iter=-1
  call model%fit(c,y,knn)
  call require(model%n_iter_==4.and.all(model%labeled_iter_==[0,0,1,2,3,4,0,0]),'CSC stable k-best ties')
  call require(copy%n_iter_==1,'sparse deep copy')
  model%max_iter=2;call model%fit(a,y,knn)
  call require(model%termination_condition_=='max_iter'.and.count(model%transduction_==-1)==2,'sparse iteration cap')
  model%criterion='threshold';model%threshold=.5_dp;model%max_iter=10;knn%n_neighbors=4
  call model%fit(a,y,knn)
  call require(model%termination_condition_=='no_change','sparse strict threshold')
  model%max_iter=1;call model%fit(c,y,knn)
  call require(model%termination_condition_=='max_iter','sparse max_iter termination precedence')
  lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500
  model%max_iter=0;call model%fit(c,y,lr)
  call require(model%n_iter_==0.and.all(model%transduction_==y),'sparse zero-epoch final refit')
  call dense%fit(x,y,lr)
  model%max_iter=10;model%threshold=.75_dp;call model%fit(a,y,lr)
  call require(all(model%transduction_==dense%transduction_),'logistic dense/sparse transduction')
  p=model%predict_proba(cq);v=model%decision_function(cq)
  call require(maxval(abs(p(:,2)-1/(1+exp(-v(:,1)))))<1.e-13_dp,'sparse logistic margin')
  lp=model%predict_log_proba(q)
  call require(maxval(abs(exp(lp)-p))<1.e-13_dp,'sparse logistic log probabilities')
  x(:,1)=x(:,1)+5;z(:,1)=z(:,1)+5;a=csr_from_dense(x);q=csr_from_dense(z)
  call model%fit(a,y,nb);call dense%fit(x,y,nb)
  p=model%predict_proba(q);v=dense%predict_proba(z);lp=model%predict_log_proba(q)
  call require(maxval(abs(p-v))<1.e-13_dp,'sparse NB final probabilities')
  call require(maxval(abs(exp(lp)-p))<1.e-13_dp,'sparse NB delegated log probabilities')
  y=[4,4,4,4,9,9,9,9];call model%fit(a,y,nb)
  call require(model%n_iter_==0.and.model%termination_condition_=='all_labeled','sparse fully labeled fit')
  call model%fit(a,y,ridge);call ridge%fit(a,y)
  v=model%decision_function(q);p=ridge%decision_function(q)
  call require(all(v==p).and.all(model%predict(q)==ridge%predict(q)),'all-labeled sparse base without probabilities')
  model%max_iter=0;y=[4,4,-1,-1,-1,-1,9,9];call model%fit(csc_from_csr(a),y,ridge)
  call require(model%n_iter_==0.and.all(model%transduction_==y),'zero-epoch sparse base without probabilities')
  ! Logical design size is 8.192 GB, with only one stored entry per row.
  allocate(wy(1024),ptr(1025),cols(1024))
  ptr=[(i,i=1,1025)];cols=1;wy=-1;wy(1)=4;wy(1024)=9
  wide=csr_from_arrays(1024,1000000,ptr,cols,[(real(i,dp),i=1,1024)])
  wquery=csr_from_arrays(2,1000000,[1,2,3],[1,1],[1._dp,1024._dp])
  model%max_iter=10;knn%n_neighbors=1;call model%fit(wide,wy,knn)
  call require(model%n_features_in_==1000000.and.model%n_iter_==1,'wide sparse self-training')
  call require(all(model%predict(wquery)==[4,9]),'wide sparse prediction')
  print *,'sparse self-training: PASS'
end program
