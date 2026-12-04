program test_logistic_cv_sparse
  use sklearn_common,only:dp,require
  use sklearn_linear_model,only:logistic_regression_cv
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  implicit none
  type(logistic_regression_cv)::dense,sparse
  type(csr_matrix)::xcsr
  real(dp)::x(72,4),weight(72)
  real(dp),allocatable::prob(:,:),other(:,:),saved(:)
  integer,allocatable::indices(:),ptr(:)
  integer::y(72),i,k,mode
  character(16)::modes(2)=[character(16)::'ovr','multinomial']
  do i=1,72
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,4),dp),0._dp];weight(i)=.2_dp+.03_dp*i
  end do
  x(1,:)=0;xcsr=csr_from_dense(x,store_zeros=.true.)
  saved=xcsr%data;indices=xcsr%indices;ptr=xcsr%indptr
  do k=2,3
    do mode=1,2
      y=[(mod(i,k)*13-7,i=1,72)]
      dense%solver='lbfgs';dense%multi_class=modes(mode);dense%cs=[.03_dp,.3_dp,1._dp];dense%cv=3;dense%tol=1.e-9_dp
      call dense%set_class_weight('balanced');sparse=dense
      call dense%fit(x,y,weight);call sparse%fit(xcsr,y,weight)
      call require(all(dense%c_==sparse%c_),'CSR CV preserves classwise C selection')
      call require(maxval(abs(dense%coef_-sparse%coef_))<1.e-6_dp,'CSR CV agrees with independent dense fit')
      call require(maxval(abs(dense%score_paths_-sparse%score_paths_))<1.e-7_dp,'CSR CV validation score curves')
      prob=dense%predict_proba(x);other=sparse%predict_proba(xcsr)
      call require(maxval(abs(prob-other))<1.e-7_dp,'CSR CV probability queries')
      call require(abs(dense%score(x,y,weight)-sparse%score(xcsr,y,weight))<1.e-14_dp,'CSR CV weighted score')
    end do
  end do
  call require(all(xcsr%data==saved).and.all(xcsr%indices==indices).and.all(xcsr%indptr==ptr),'CV fitting preserves CSR storage')
  sparse%refit=.false.;sparse%scoring='neg_log_loss';call sparse%fit(xcsr,y,weight)
  call require(size(sparse%n_iter_per_class_)==0.and.size(sparse%coefs_paths_,1)==3,'sparse CV no-refit lifecycle')
  call require(sparse%score(xcsr,y,weight)<=0,'CSR CV log-loss scoring')
  sparse%refit=.true.;sparse%scoring='accuracy';call sparse%fit(x,y)
  call require(sparse%n_features_in_==4.and.size(sparse%cv_splits_)==3,'CV dense refit after CSR')
  print *,'CSR LogisticRegressionCV modes, weights, scoring, input storage and refit lifecycle: PASS'
end program
