program test_calibration_pipeline
 use sklearn,only:dp,pipeline,standard_scaler,logistic_regression,calibrated_classifier_cv,csr_matrix,csr_from_dense,linear_regression,svc,frozen_estimator,kneighbors_classifier,polynomial_features
 use sklearn_common,only:require
 use sklearn_pairwise_protocol,only:component_pairwise
 implicit none
 type(pipeline),target::base
 type(pipeline)::manual,inner,single,nested,leading
 type(polynomial_features)::poly
 type(standard_scaler)::scale,fold_scale
 type(logistic_regression)::lr,fold_lr
 type(linear_regression)::reg
 type(calibrated_classifier_cv)::model,sparse_model,prefitted
 type(csr_matrix)::s
 type(kneighbors_classifier)::knn
 type(svc),target::svm
 type(frozen_estimator)::frozen
 real(dp)::x(36,3),w(36),gram(36,36),query(7,36)
 real(dp),allocatable::before(:,:),after(:,:),p(:,:),q(:,:),z(:,:)
 integer::y(36),i,j
 integer,allocatable::train(:)
 character(32)::mode
 do i=1,36
  x(i,:)=[1.5_dp+sin(i*.31_dp),.4_dp+cos(i*.71_dp),sin(i*.17_dp)]
  y(i)=merge(-7,11,mod(i,2)==0);w(i)=1+mod(i,5)*.2_dp
 enddo
 w(1)=0;s=csr_from_dense(x);scale%with_mean=.false.
 lr%solver='newton-cg';lr%c=.7_dp;lr%max_iter=1000;lr%tol=1.e-10_dp;lr%warm_start=.true.
 allocate(base%steps(2));base%steps(1)%name='scale';allocate(base%steps(1)%model,source=scale)
 base%steps(2)%name='clf';allocate(base%steps(2)%model,source=lr)
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('unfitted');model%prefit=.true.;call model%fit(x,y,base);error stop 'unfitted Pipeline accepted'
 case('regressor')
  deallocate(base%steps(2)%model);allocate(base%steps(2)%model,source=reg)
  call model%fit(x,y,base);error stop 'regression Pipeline accepted'
 case('empty')
  deallocate(base%steps);call model%fit(x,y,base);error stop 'empty Pipeline accepted'
 end select
 call base%fit(x,y,w);before=base%predict_proba(x);model%cv=3;sparse_model=model
 call model%fit(x,y,base,w);p=model%predict_proba(x)
 call sparse_model%fit(s,y,base,w);q=sparse_model%predict_proba(s)
 call require(maxval(abs(p-q))<3.e-7_dp,'dense and CSR Pipeline calibration agree')
 after=base%predict_proba(x);call require(all(before==after),'fitted caller Pipeline remains unchanged')
 train=model%cv_splits_(1)%train;fold_lr=lr
 ! Match the no-centering prototype. Source Pipeline fit weights are ignored.
 fold_scale%with_mean=.false.;z=fold_scale%fit_transform(x(train,:));call fold_lr%fit(z,y(train))
 select type(fitted=>model%calibrated_classifiers_(1)%estimator_)
 type is(pipeline)
  select type(tail=>fitted%steps(2)%model)
  class is(logistic_regression)
   call require(maxval(abs(tail%coef_-fold_lr%coef_))<1.e-12_dp,'calibration weights do not reach Pipeline fitting')
  class default;error stop 'wrong fitted Pipeline classifier'
  end select
 class default;error stop 'wrong calibrated Pipeline type'
 end select
 prefitted%prefit=.true.;prefitted%method='isotonic';call prefitted%fit(s,y,base,w);q=prefitted%predict_proba(s)
 call require(maxval(abs(sum(q,dim=2)-1))<1.e-14_dp,'prefit Pipeline CSR probabilities')
 frozen%estimator=>base
 model=calibrated_classifier_cv();model%cv=3;call model%fit(s,y,frozen,w);q=model%predict_proba(s)
 call require(maxval(abs(sum(q,dim=2)-1))<1.e-14_dp,'Frozen Pipeline CSR calibration responses')
 allocate(manual%steps(2));manual%steps(1)%name='scale';allocate(manual%steps(1)%model,source=scale)
 allocate(inner%steps(2));inner%steps(1)%name='poly';allocate(inner%steps(1)%model,source=poly)
 inner%steps(2)%name='clf';allocate(inner%steps(2)%model,source=lr)
 manual%steps(2)%name='inner';allocate(manual%steps(2)%model,source=inner)
 model=calibrated_classifier_cv();model%cv=3;sparse_model=model
 call model%fit(x,y,manual,w);call sparse_model%fit(s,y,manual,w)
 p=model%predict_proba(x);q=sparse_model%predict_proba(s)
 call require(maxval(abs(p-q))<3.e-6_dp,'nested polynomial Pipeline CSR fitting and decisions')
 svm%kernel='precomputed';svm%random_state=17
 allocate(single%steps(1));single%steps(1)%name='clf';allocate(single%steps(1)%model,source=svm)
 allocate(nested%steps(1));nested%steps(1)%name='inner';allocate(nested%steps(1)%model,source=single)
 allocate(leading%steps(2));leading%steps(1)%name='none';leading%steps(1)%action='passthrough'
 leading%steps(2)%name='clf';allocate(leading%steps(2)%model,source=svm)
 frozen%estimator=>svm
 call require(component_pairwise(single).and.component_pairwise(nested),'recursive Pipeline pairwise input tags')
 call require(component_pairwise(frozen).and..not.component_pairwise(leading),'Frozen and leading passthrough input tags')
 knn%metric='precomputed';knn%weights='distance';knn%n_neighbors=3
 deallocate(single%steps(1)%model);allocate(single%steps(1)%model,source=knn)
 deallocate(nested%steps(1)%model);allocate(nested%steps(1)%model,source=single)
 do i=1,36
  do j=1,36;gram(i,j)=sqrt(sum((x(i,:)-x(j,:))**2));enddo
 enddo
 do i=1,7
  do j=1,36;query(i,j)=sqrt(sum((x(i,:)+.03_dp-x(j,:))**2));enddo
 enddo
 model=calibrated_classifier_cv();model%cv=3;model%ensemble=.false.;sparse_model=model
 call model%fit(gram,y,nested,w);call sparse_model%fit(csr_from_dense(gram),y,nested,w)
 p=model%predict_proba(query);q=sparse_model%predict_proba(csr_from_dense(query))
 call require(maxval(abs(p-q))<3.e-6_dp,'nested pairwise Pipeline calibration dense/CSR')
 print *,'Pipeline calibration bridge: PASS'
end program
