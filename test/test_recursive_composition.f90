program test_recursive_composition
  use sklearn,only:dp,rfe,rfecv,pipeline,standard_scaler,linear_regression,ridge,logistic_regression,poisson_regressor, &
    grid_search_cv,param,parameter_set,composition_matrix,feature_string,csr_matrix,csr_from_dense
  use sklearn_common,only:require
  use sklearn_search_adapters,only:reset_search_clone,set_search_params
  use sklearn_metrics,only:r2_score,d2_tweedie_score
  implicit none
  type(rfe)::selector,classifier,glm_selector
  type(rfecv)::cv,glm_cv
  type(ridge)::reg
  type(linear_regression)::tail
  type(logistic_regression)::lr
  type(poisson_regressor)::glm
  type(standard_scaler)::scale
  type(pipeline)::chain,prefix,nested,reg_tail,class_tail,cv_tail,glm_tail
  type(grid_search_cv)::search,cls_search
  type(parameter_set)::params
  type(csr_matrix)::a
  type(composition_matrix)::mapped,inverse
  type(feature_string),allocatable::names(:)
  real(dp)::x(48,6),y(48),positive(48),w(48),real_labels(48)
  real(dp),allocatable::prediction(:),prob(:,:),logs(:,:),margin(:,:),saved(:),selected(:,:)
  integer::i,j,labels(48)
  character(32)::mode
  do i=1,48
    do j=1,6;x(i,j)=sin(i*j*.71_dp)+cos(i*(j+1)*.19_dp);enddo
  enddo
  y=2*x(:,2)-1.7*x(:,4);positive=exp(.3_dp+.4_dp*x(:,2)-.2_dp*x(:,4))
  labels=merge(9,-4,y>0);real_labels=real(labels,dp);w=[(1+mod(i,7)*.2_dp,i=1,48)]
  a=csr_from_dense(x);scale%with_mean=.false.
  reg%alpha=.1_dp;reg%solver='lsqr';reg%tol=1.e-10_dp;reg%max_iter=1000
  lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500
  allocate(selector%estimator,source=reg);selector%n_features_to_select=2
  allocate(classifier%estimator,source=lr);classifier%n_features_to_select=2
  allocate(cv%estimator,source=reg);cv%cv=3;cv%min_features_to_select=1
  allocate(reg_tail%steps(1));reg_tail%steps(1)%name='select';allocate(reg_tail%steps(1)%model,source=selector)
  allocate(class_tail%steps(1));class_tail%steps(1)%name='select';allocate(class_tail%steps(1)%model,source=classifier)
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('no_target');call reg_tail%fit(x);error stop 'missing vector target accepted'
  case('matrix_target');call reg_tail%fit(x,reshape(y(:47),[47,1]));error stop 'matrix target row mismatch accepted'
  case('bad_weight_shape');call reg_tail%fit(x,y,w(:47));error stop 'invalid fit weights accepted'
  case('no_proba');call reg_tail%fit(x,y);prob=reg_tail%predict_proba(x);error stop 'regression proba accepted'
  case('bad_step','zero_count','cv_count')
    allocate(params%items(1));params%items(1)%name='step';params%items(1)%value=param(1._dp)
    if(mode=='zero_count')then
      params%items(1)%name='n_features_to_select';params%items(1)%value=param(0)
    endif
    if(mode=='cv_count')then
      params%items(1)%name='n_features_to_select';params%items(1)%value=param(1);call set_search_params(cv,params)
    else
      call set_search_params(selector,params)
    endif
    error stop 'invalid selector parameter accepted'
  end select
  allocate(chain%steps(3));chain%steps(1)%name='scale';chain%steps(2)%name='select';chain%steps(3)%name='tail'
  allocate(chain%steps(1)%model,source=scale);allocate(chain%steps(2)%model,source=selector);allocate(chain%steps(3)%model,source=tail)
  call chain%fit(a,y);prediction=chain%predict(x)
  call require(maxval(abs(prediction-y))<1.e-8_dp,'CSR recursive selection Pipeline prediction')
  prefix=chain%slice(1,2);mapped=prefix%transform_mixed(a);inverse=prefix%inverse_transform_mixed(mapped%sparse)
  selected=inverse%sparse%to_dense();names=prefix%get_feature_names_out()
  call require(size(names)==2.and.names(1)%text=='x1'.and.names(2)%text=='x3','Pipeline selected feature names')
  call require(maxval(abs(selected(:,[2,4])-x(:,[2,4])))<1.e-13_dp,'sparse selector/scaler inverse')
  allocate(nested%steps(2));nested%steps(1)%name='prefix';nested%steps(2)%name='tail'
  allocate(nested%steps(1)%model,source=prefix);allocate(nested%steps(2)%model,source=tail)
  call nested%fit(a,y);call require(maxval(abs(nested%predict(x)-y))<1.e-8_dp,'nested selector Pipeline')
  call reg_tail%fit(a,y);call require(reg_tail%score(a,y,w)>.999_dp,'predictive RFE tail with weighted score')
  call class_tail%fit(a,real_labels);prob=class_tail%predict_proba(a);logs=class_tail%predict_log_proba(x);margin=class_tail%decision_function(x)
  call require(all(class_tail%bridge_classes()==[-4,9]),'recursive-tail class metadata')
  call require(maxval(abs(exp(logs)-prob))<1.e-12_dp,'delegated log probabilities')
  call require(maxval(abs(prob(:,2)-1/(1+exp(-margin(:,1)))))<1.e-12_dp,'delegated margins')
  call require(class_tail%score(a,real_labels,w)>.9_dp,'weighted classifier score')
  allocate(cv_tail%steps(1));cv_tail%steps(1)%name='select';allocate(cv_tail%steps(1)%model,source=cv)
  call cv_tail%fit(a,y);mapped=cv_tail%transform_mixed(a)
  call require(cv_tail%score(x,y)>.99_dp.and.mapped%n_cols()>=1,'RFECV predictive and transforming tail')
  saved=reg_tail%predict(x);call reset_search_clone(reg_tail)
  select type(model=>reg_tail%steps(1)%model)
  type is(rfe);call require(.not.allocated(model%estimator_).and..not.allocated(model%support_),'search clone clears selector learned state')
  end select
  allocate(search%estimator,source=selector);search%cv=3;search%scoring='r2'
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(2))
  search%param_grid(1)%axes(1)%name='n_features_to_select';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
  search%param_grid(1)%axes(2)%name='estimator__alpha';search%param_grid(1)%axes(2)%values=[param(.01_dp),param(.1_dp)]
  call search%fit(x,y);call require(search%best_index_>0.and.search%score(x,y)>.999_dp,'standalone RFE search and refit')
  mapped=search%transform_mixed(x);selected=search%inverse_transform(mapped%dense)
  call require(size(mapped%dense,2)==2.and.size(selected,2)==6,'search transformation delegation')
  allocate(cls_search%estimator,source=class_tail);cls_search%cv=3;cls_search%scoring='accuracy'
  allocate(cls_search%param_grid(1));allocate(cls_search%param_grid(1)%axes(1))
  cls_search%param_grid(1)%axes(1)%name='select__estimator__C';cls_search%param_grid(1)%axes(1)%values=[param(.5_dp),param(1._dp)]
  call cls_search%fit(x,labels);call require(cls_search%score(x,labels)>.9_dp,'nested classifier constructor search')
  allocate(params%items(2));params%items(1)%name='n_features_to_select';params%items(1)%value=param()
  params%items(2)%name='step';params%items(2)%value=param(2)
  call set_search_params(selector,params)
  call require(.not.selector%use_fraction.and.selector%n_features_to_select==0.and.selector%step==2,'None count and integer step adapters')
  params%items(1)%name='cv';params%items(1)%value=param()
  params%items(2)%name='min_features_to_select';params%items(2)%value=param(2)
  call set_search_params(cv,params);call require(cv%cv==5.and.cv%min_features_to_select==2,'RFECV scalar parameter dispatch')
  glm%alpha=.1_dp;glm%tol=1.e-10_dp;glm%max_iter=100
  allocate(glm_selector%estimator,source=glm);glm_selector%n_features_to_select=2
  call glm_selector%fit(x,positive);prediction=glm_selector%predict(x)
  call require(abs(glm_selector%score(x,positive)-d2_tweedie_score(positive,prediction,power=1._dp))<1.e-12_dp,'GLM default is D2 deviance')
  call require(abs(glm_selector%score(a,positive,w)-d2_tweedie_score(positive,prediction,power=1._dp,sample_weight=w))<1.e-12_dp,'weighted GLM score')
  call require(abs(glm_selector%score(x,positive)-r2_score(positive,prediction))>1.e-5_dp,'GLM default distinguishes D2 from R2')
  allocate(glm_cv%estimator,source=glm);glm_cv%cv=3;glm_cv%min_features_to_select=2;glm_cv%step=2
  call glm_cv%fit(a,positive);prediction=glm_cv%predict(x)
  call require(abs(glm_cv%score(x,positive)-r2_score(positive,prediction))<1.e-12_dp,'RFECV default remains R2 for GLM')
  call require(abs(glm_cv%score(a,positive,w)-r2_score(positive,prediction,sample_weight=w))<1.e-12_dp,'RFECV weighted default remains R2')
  print *,'Recursive composition: PASS'
end program
