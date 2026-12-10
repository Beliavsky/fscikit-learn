program test_ridge_class_cv_sparse
  use sklearn_common,only:dp,require
  use sklearn_csc,only:csc_matrix,csc_from_csr
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_ridge_classification,only:ridge_classifier,ridge_classifier_cv
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(ridge_classifier_cv)::dense,sparse,column
  type(ridge_classifier)::base
  type(csr_matrix)::xcsr,large
  type(csc_matrix)::xcsc
  real(dp)::x(18,3),w(18)
  integer::y(18),ym(18,3),i,j,head
  integer,allocatable::ptr(:),cols(:)
  real(dp),allocatable::values(:),decision(:,:),other(:,:)
  do i=1,18
    x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
    y(i)=merge(9,-3,mod(i,3)==0);w(i)=.5_dp+real(i,dp)/18
    ym(i,:)=[mod(i,2),mod(i,3)/2,mod(i,4)/3]
  enddo
  xcsr=csr_from_dense(x);dense%store_cv_results=.true.;sparse%store_cv_results=.true.
  call dense%fit(x,y,w);call sparse%fit(xcsr,y,w)
  xcsc=csc_from_csr(xcsr);call column%fit(xcsc,y,w)
  call require(column%alpha_==sparse%alpha_.and.maxval(abs(column%coef_-sparse%coef_))<1.e-10_dp,'CSC fitting matches CSR')
  call require(all(column%predict(xcsc)==sparse%predict(xcsr)),'CSC query agrees with CSR')
  call require(dense%alpha_==sparse%alpha_,'CSR LOO alpha matches dense')
  call require(maxval(abs(dense%cv_scores_-sparse%cv_scores_))<1.e-8_dp,'CSR LOO errors match dense')
  call require(maxval(abs(dense%cv_results_-sparse%cv_results_))<1.e-8_dp,'CSR stored errors match independent dense solve')
  decision=sparse%decision_function(xcsr);other=dense%decision_function(x)
  call require(maxval(abs(decision-other))<1.e-8_dp,'CSR selected model matches dense')
  call require(all(sparse%predict(xcsr)==sparse%predict(x)),'sparse and dense queries agree')
  sparse%scoring='accuracy';dense%scoring='accuracy'
  call sparse%fit(xcsr,ym,w);call dense%fit(x,ym,w)
  call require(maxval(abs(sparse%cv_results_-dense%cv_results_))<1.e-8_dp,'matrix named LOO predictions agree')
  call require(all(sparse%predict_matrix(xcsr)==dense%predict_matrix(x)),'matrix sparse prediction')
  sparse%cv=3;sparse%store_cv_results=.false.;sparse%scoring='balanced_accuracy'
  call sparse%fit(xcsr,y,2._dp)
  call require(allocated(sparse%cv_results_),'disabled storage retains earlier LOO results')
  call column%fit(xcsc,ym,2._dp)
  call require(column%score(xcsc,ym)>=0.and.column%score(xcsc,ym)<=1,'CSC scalar weights and matrix scores')
  xcsr%data=[xcsr%data,ieee_value(0._dp,ieee_quiet_nan)];xcsr%indices=[xcsr%indices,1]
  call column%fit(xcsr,y,w)
  call require(all(column%predict(xcsr)==column%predict(x)), 'unused CSR capacity is ignored')
  xcsc%data=[xcsc%data,ieee_value(0._dp,ieee_quiet_nan)];xcsc%indices=[xcsc%indices,1]
  call base%fit(xcsc,y,w)
  call require(all(base%predict(xcsc)==base%predict(x)), 'unused CSC capacity is ignored')
  call base%fit(xcsr,y,w)
  call require(base%score(xcsr,y)>=0.and.base%score(xcsr,y)<=1,'base CSR classifier score')
  ! A dense 2000-by-100000 design would need 1.6 GB. Two stored features
  ! exercise matrix-free explicit folds and final refitting without that copy.
  allocate(ptr(2001),cols(2000),values(2000))
  ptr=[(i,i=1,2001)];cols=[(1+mod(i,2),i=1,2000)];values=1
  large=csr_from_arrays(2000,100000,ptr,cols,values)
  sparse=ridge_classifier_cv();sparse%cv=2
  call sparse%fit(large,[(mod(i,2),i=1,2000)])
  call require(sparse%score(large,[(mod(i,2),i=1,2000)])==1,'large sparse CV fit remains sparse')
  print *,'Sparse RidgeClassifierCV LOO, named scoring, folds, storage and matrix-free refits passed'
end program
