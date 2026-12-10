program test_recursive_weights
  use sklearn,only:dp,rfe,rfecv,ridge,logistic_regression,poisson_regressor,pipeline,grid_search_cv,param, &
    csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,passive_aggressive_classifier,ridge_classifier, &
    random_forest_regressor,random_forest_classifier
  use sklearn_common,only:require
  use sklearn_metrics,only:r2_score
  implicit none
  type(rfe)::selector,other,classifier,unsupported
  type(rfecv)::cv,cv_other
  type(ridge)::reg,ref
  type(logistic_regression)::lr,lr_ref
  type(poisson_regressor)::glm
  type(passive_aggressive_classifier)::pa
  type(ridge_classifier)::rc
  type(random_forest_regressor)::forest,forest_ref
  type(random_forest_classifier)::forest_class,forest_class_ref
  type(pipeline)::pipe
  type(grid_search_cv)::search
  type(csr_matrix)::a,converted
  type(csc_matrix)::b
  real(dp)::x(48,6),y(48),w(48),score_weights(48),positive(48)
  real(dp),allocatable::mapped(:,:),prediction(:),coef(:)
  integer::i,j,labels(48)
  character(32)::mode
  do i=1,48
    do j=1,6;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
  enddo
  y=2*x(:,2)-1.7*x(:,4)+.3_dp*sin([(i*.3_dp,i=1,48)])
  w=[(merge(8._dp,.15_dp,mod(i,4)==0),i=1,48)];score_weights=w(48:1:-1)
  labels=merge(9,-4,y>0);positive=exp(.3_dp+.2_dp*y)
  a=csr_from_dense(x);b=csc_from_csr(a)
  reg%alpha=.3_dp;reg%solver='lsqr';reg%tol=1.e-11_dp;reg%max_iter=1000
  lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500
  allocate(selector%estimator,source=reg);selector%n_features_to_select=2
  allocate(cv%estimator,source=reg);cv%cv=3;cv%min_features_to_select=1;cv%step=2
  allocate(classifier%estimator,source=lr);classifier%n_features_to_select=2
  allocate(unsupported%estimator,source=pa);unsupported%n_features_to_select=2
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('length');call selector%fit(x,y,sample_weight=w(:47));error stop 'bad weight length accepted'
  case('sparse_length');call selector%fit(a,y,sample_weight=w(:47));error stop 'bad sparse weight length accepted'
  case('nonfinite')
    block
      use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
      w(1)=ieee_value(0._dp,ieee_quiet_nan)
    end block
    call selector%fit(b,y,sample_weight=w);error stop 'nonfinite weights accepted'
  case('cv_length');call cv%fit(x,y,cv_sample_weight=w(:47));error stop 'bad CV weight length accepted'
  case('rfe_cv');call selector%fit(x,y,cv_sample_weight=w);error stop 'RFE scoring weights accepted'
  case('unsupported');call unsupported%fit(a,labels,sample_weight=w);error stop 'unsupported weighted base accepted'
  end select
  call selector%fit(x,y,sample_weight=w);mapped=selector%transform(x)
  ref=reg;call ref%fit(mapped,y,w)
  call require(maxval(abs(selector%predict(x)-ref%predict(mapped)))<1.e-12_dp,'weighted RFE final base')
  other=selector;converted=other%fit_transform(a,y,sample_weight=w);mapped=converted%to_dense()
  call require(all(other%ranking_==selector%ranking_),'CSR weighted elimination ranks')
  call other%fit(b,nint(y),sample_weight=w)
  call require(other%score(b,real(nint(y),dp))>.5_dp,'CSC integer regression weights')
  call classifier%fit(b,real(labels,dp),sample_weight=w);mapped=classifier%transform(x)
  lr_ref=lr;call lr_ref%fit(mapped,labels,w)
  call require(maxval(abs(classifier%predict_proba(a)-lr_ref%predict_proba(mapped)))<1.e-12_dp,'weighted classifier final base')
  mapped=classifier%fit_transform(x,labels,sample_weight=w)
  call require(maxval(abs(classifier%predict_proba(x)-lr_ref%predict_proba(mapped)))<1.e-12_dp,'integer weighted fit_transform')
  call cv%fit(a,y,sample_weight=w,cv_sample_weight=score_weights)
  cv_other=cv;call cv_other%fit(b,y,sample_weight=w,cv_sample_weight=score_weights)
  call require(all(cv%ranking_==cv_other%ranking_),'weighted CV CSR/CSC selection')
  call require(maxval(abs(cv%cv_results_%split_test_score-cv_other%cv_results_%split_test_score))<1.e-12_dp,'independent CV weight slicing')
  call require(abs(cv%score(x,y,w)-r2_score(y,cv%predict(x),sample_weight=w))<1.e-12_dp,'weighted CV public score')
  allocate(pipe%steps(1));pipe%steps(1)%name='select';allocate(pipe%steps(1)%model,source=selector)
  call pipe%fit(a,y,w)
  call require(maxval(abs(pipe%predict(x)-selector%predict(x)))<1.e-12_dp,'weighted Pipeline tail')
  allocate(search%estimator,source=pipe);search%cv=3;search%scoring='auto'
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='select__estimator__alpha'
  search%param_grid(1)%axes(1)%values=[param(.1_dp),param(.3_dp)]
  call search%fit(x,y,w);call require(search%score(x,y)>.8_dp,'weighted recursive Pipeline search')
  deallocate(classifier%estimator);allocate(classifier%estimator,source=rc)
  call classifier%fit(a,labels,sample_weight=w)
  call require(classifier%score(a,labels)>.8_dp,'weighted sparse RidgeClassifier special dispatch')
  forest%n_estimators=5;forest%max_depth=3;forest%random_state=17
  call other%fit(a,y,estimator=forest,sample_weight=w);mapped=other%transform(x)
  forest_ref=forest;call forest_ref%fit(mapped,y,w)
  call require(maxval(abs(other%predict(x)-forest_ref%predict(mapped)))<1.e-12_dp,'weighted sparse forest and per-fit override')
  forest_class%n_estimators=5;forest_class%max_depth=3;forest_class%random_state=17
  call classifier%fit(x,labels,estimator=forest_class,sample_weight=w);mapped=classifier%transform(x)
  forest_class_ref=forest_class;call forest_class_ref%fit(mapped,labels,w)
  call require(maxval(abs(classifier%predict_proba(x)-forest_class_ref%predict_proba(mapped)))<1.e-12_dp,'weighted forest classifier dispatch')
  print *,'Recursive weights: PASS'
end program
