program test_pipeline_classification
 use sklearn,only:dp,pipeline,standard_scaler,decision_tree_classifier,gaussian_nb,mlp_classifier, &
  cross_validate,cross_val_predict,cross_validation_options,cross_validation_result,matrix_cv_prediction, &
  grid_search_cv,param,multioutput_probability,mean_squared_error,make_scorer,metric_response,parameter_set
 use sklearn_common,only:require
 implicit none
 type(pipeline)::model,manual,nested
 type(standard_scaler)::scaler
 type(decision_tree_classifier)::tree,fresh_tree
 type(gaussian_nb)::normal
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(matrix_cv_prediction)::oof,response
 type(grid_search_cv)::search
 type(multioutput_probability),allocatable::prob(:),expected(:)
 real(dp)::x(36,3),weights(36),value
 real(dp),allocatable::z(:,:),original(:,:)
 integer::labels(36,2),i,j
 integer,allocatable::prediction(:,:),train(:),test(:)
 do i=1,36
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
 end do
 labels(:,1)=mod([(i,i=1,36)],2);labels(:,2)=mod([(i/2,i=1,36)],2)
 weights=1;weights(:3)=0;tree%random_state=42;tree%max_depth=3;fresh_tree=tree
 allocate(model%steps(2));model%steps(1)%name='scale';allocate(model%steps(1)%model,source=scaler)
 model%steps(2)%name='model';allocate(model%steps(2)%model,source=tree)
 manual=model;call model%fit(x,labels,weights)
 z=scaler%fit_transform(x);call tree%fit(z,labels,weights)
 prediction=model%predict_class_matrix(x)
 call require(all(prediction==tree%predict_multi(z)),'Pipeline joint classification matches explicit preprocessing')
 call require(allocated(model%classes_multi_).and..not.allocated(model%classes_),'Pipeline owns class-list metadata')
 call require(size(model%classes_multi_)==2,'Pipeline class metadata output count')
 value=sum(merge(weights,0._dp,all(prediction==labels,dim=2)))/sum(weights)
 call require(abs(model%score(x,labels,weights)-value)<1.e-14_dp,'weighted Pipeline subset accuracy')
 prob=model%predict_proba_multioutput(x)
 response=model%response_matrix(x,'predict_proba')
 do j=1,2
  call require(all(prob(j)%values==response%outputs(j)%values),'owned probability response list')
  call require(all(prob(j)%classes==model%classes_multi_(j)%values),'probability columns carry fitted classes')
 end do
 response=model%response_matrix(x,'predict_log_proba')
 do j=1,2
  call require(all(abs(exp(response%outputs(j)%values)-prob(j)%values)<1.e-14_dp),'Pipeline log probability lists')
 end do
 original=model%predict_matrix(x)
 options%cv=3;options%return_estimator=.true.;options%return_indices=.true.;options%scoring='accuracy'
 cv=cross_validate(model,x,labels,options);oof=cross_val_predict(model,x,labels,options)
 do i=1,3
  train=cv%indices(i)%train;test=cv%indices(i)%test
  call manual%fit(x(train,:),labels(train,:));prediction=manual%predict_class_matrix(x(test,:))
  call require(all(prediction==int(oof%values(test,:))),'Pipeline classification out-of-fold sample order')
  value=sum(merge(1._dp,0._dp,all(prediction==labels(test,:),dim=2)))/size(test)
  call require(abs(value-cv%test_score(i,1))<1.e-14_dp,'Pipeline matrix CV accuracy')
  select type(fold_model=>cv%estimators(i)%model)
  type is(pipeline)
   call require(all(fold_model%predict_class_matrix(x(test,:))==prediction),'returned classifier Pipeline owns fitted state')
  class default;call require(.false.,'returned estimator must be Pipeline')
  end select
 end do
 call require(all(model%predict_matrix(x)==original),'classifier CV preserves pretrained prototype')
 allocate(search%estimator,source=model);allocate(search%param_grid(1))
 allocate(search%param_grid(1)%axes(1));search%param_grid(1)%axes(1)%name='model__max_depth'
 search%param_grid(1)%axes(1)%values=[param(1),param(2),param(3)];search%cv=3;search%scoring='accuracy'
 call search%fit(x,labels);prediction=search%predict_class_matrix(x)
 call require(all(shape(prediction)==[36,2]),'Pipeline joint classifier search refit')
 options%metric=make_scorer(loss,greater_is_better=.false.);cv=cross_validate(model,x,labels,options)
 call require(all(cv%test_score<=0),'custom loss scorer sees Pipeline classification responses')
 call model%fit(x,labels(:,1))
 call require(allocated(model%classes_).and..not.allocated(model%classes_multi_),'vector refit clears joint class metadata')
 call require(size(model%predict_class(x))==36,'vector classifier API remains available')
 allocate(nested%steps(2));nested%steps(1)%name='skip';nested%steps(1)%action='passthrough'
 nested%steps(2)%name='nested';allocate(nested%steps(2)%model,source=manual)
 call nested%fit(x,labels);prediction=nested%predict_class_matrix(x)
 call manual%fit(x,labels)
 call require(all(prediction==manual%predict_class_matrix(x)),'nested Pipeline classification delegates matrix targets')
 deallocate(model%steps(2)%model);allocate(model%steps(2)%model,source=normal)
 call model%fit(x,labels(:,:1));prediction=model%predict_class_matrix(x)
 call require(all(shape(prediction)==[36,1]),'one-column matrix targets bind native vector classifiers')
 response=model%response_matrix(x,'predict_log_proba')
 call require(all(shape(response%values)==[36,2]),'one-column GaussianNB Pipeline log probabilities')
 print *,'matrix Pipeline classification tests passed'
contains
 real(dp) function loss(y,r,kwargs,sample_weight)result(value)
  real(dp),intent(in)::y(:,:)
  type(metric_response),intent(in)::r
  type(parameter_set),intent(in)::kwargs
  real(dp),optional,intent(in)::sample_weight(:)
  value=mean_squared_error(y,r%values,sample_weight=sample_weight)
 end function
end program
