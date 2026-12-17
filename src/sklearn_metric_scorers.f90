! make_scorer / _get_response_values: sklearn 1.6.1 (BSD-3-Clause).
! Typed callbacks and owned parameter storage are original MIT integration.
module sklearn_metric_scorers
 use sklearn_outlier_bridge,only:outlier_supported,outlier_method_supported
 use sklearn_transformer_protocol,only:dense_transformer
 use sklearn_common,only:dp,require,label_index
 use sklearn_parameter_space,only:parameter_set,parameter_value
 use sklearn_search_adapters,only:search_classifier,search_labels,search_regression, &
  search_probabilities,search_decisions,search_classes
 use sklearn_base_dispatch,only:base_proba,base_decision
 use sklearn_matrix_models,only:matrix_model_classifier,matrix_model_response,metric_response=>matrix_prediction
 use sklearn_matrix_regression,only:matrix_regressor_supported
 use sklearn_matrix_responses,only:list_metadata
 use sklearn_pipeline,only:pipeline
 use sklearn_multioutput,only:multi_output_classifier,multi_output_regressor,classifier_chain,regressor_chain
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_neural_network,only:mlp_classifier
 use sklearn_neighbors,only:kneighbors_classifier,radius_neighbors_classifier
 use sklearn_dummy,only:dummy_classifier
 use sklearn_tree,only:decision_tree_classifier
 use sklearn_ensemble,only:random_forest_classifier
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 private
 public::make_scorer,metric_scorer,metric_response
 abstract interface
  real(dp) function metric_function(y,response,kwargs,sample_weight) result(value)
   import dp,metric_response,parameter_set
   real(dp),intent(in)::y(:,:)
   type(metric_response),intent(in)::response
   type(parameter_set),intent(in)::kwargs
   real(dp),optional,intent(in)::sample_weight(:)
  end function
 end interface
 type::metric_scorer
  private
  procedure(metric_function),pointer,nopass::func=>null()
  type(parameter_set)::kwargs
  character(:),allocatable::methods(:)
  integer::sign=1
 contains
  procedure::configured
  procedure::prepare_response=>response_values
  procedure::selected_method
  procedure,private::score_response_matrix,score_response_real,score_response_integer
  generic::score_response=>score_response_matrix,score_response_real,score_response_integer
  procedure,private::score_real,score_integer,score_matrix,score_integer_matrix,score_logical_matrix
  generic::score=>score_real,score_integer,score_matrix,score_integer_matrix,score_logical_matrix
 end type
 interface make_scorer
  module procedure make_scalar,make_list
 end interface
contains
 function make_scalar(score_func,response_method,greater_is_better,kwargs) result(scorer)
  procedure(metric_function)::score_func
  character(*),optional,intent(in)::response_method
  logical,optional,intent(in)::greater_is_better
  type(parameter_set),optional,intent(in)::kwargs
  type(metric_scorer)::scorer
  character(:),allocatable::method
  method='predict';if(present(response_method))method=response_method
  if(method=='default')method='predict'
  call require(method=='predict'.or.method=='predict_proba'.or.method=='decision_function', &
   'make_scorer response_method is invalid')
  scorer=make_list(score_func,[method],greater_is_better,kwargs)
 end function
 function make_list(score_func,response_method,greater_is_better,kwargs) result(scorer)
  procedure(metric_function)::score_func
  character(*),intent(in)::response_method(:)
  logical,optional,intent(in)::greater_is_better
  type(parameter_set),optional,intent(in)::kwargs
  type(metric_scorer)::scorer
  scorer%func=>score_func;scorer%methods=response_method
  if(present(greater_is_better))then
   if(.not.greater_is_better)scorer%sign=-1
  end if
  if(present(kwargs))scorer%kwargs=kwargs
 end function
 logical function configured(self)
  class(metric_scorer),intent(in)::self
  configured=associated(self%func)
 end function
 recursive logical function available(model,method) result(ok)
  class(*),intent(in)::model
  character(*),intent(in)::method
  ok=.false.
  if(outlier_supported(model))then
   ok=outlier_method_supported(model,method);return
  end if
  if(method=='predict')then
   ok=.true.;return
  end if
  if(method/='predict_proba'.and.method/='decision_function')return
  select type(model)
  type is(pipeline)
   if(allocated(model%steps))then
    if(size(model%steps)>0)then
     if(allocated(model%steps(size(model%steps))%model)) &
      ok=available(model%steps(size(model%steps))%model,method)
    end if
   end if
  type is(mlp_classifier);ok=method=='predict_proba'
  type is(kneighbors_classifier);ok=method=='predict_proba'
  type is(radius_neighbors_classifier);ok=method=='predict_proba'
  type is(dummy_classifier);ok=method=='predict_proba'
  type is(multi_output_classifier);ok=method=='predict_proba'
  type is(classifier_chain)
   ok=method=='predict_proba'
   if(method=='decision_function'.and.allocated(model%estimators_))then
    if(size(model%estimators_)>0)then
     if(allocated(model%estimators_(1)%estimator_))ok=base_decision(model%estimators_(1)%estimator_)
    end if
   end if
  type is(one_vs_rest_classifier)
   if(allocated(model%estimators_))then
    if(size(model%estimators_)>0)then
     ok=model%estimators_(1)%constant_
     if(allocated(model%estimators_(1)%estimator_))then
      if(method=='predict_proba')ok=base_proba(model%estimators_(1)%estimator_)
      if(method=='decision_function')ok=base_decision(model%estimators_(1)%estimator_)
     end if
    end if
   end if
  class is(dense_transformer);ok=model%bridge_supports(method)
  class is(random_forest_classifier);ok=method=='predict_proba'
  class default
   if(method=='predict_proba')ok=base_proba(model)
   if(method=='decision_function')ok=base_decision(model)
  end select
 end function
 logical function matrix_registry(model)result(ok)
  class(*),intent(in)::model
  ok=matrix_model_classifier(model).or.matrix_regressor_supported(model)
  select type(model)
  type is(pipeline);ok=model%target_rank_==2
  type is(multi_output_regressor);ok=.true.
  type is(regressor_chain);ok=.true.
  end select
 end function
 function response_values(self,model,x,raw_response)result(response)
  class(metric_scorer),intent(in)::self
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  type(metric_response),optional,intent(in)::raw_response
  type(metric_response)::response
  type(parameter_value)::positive
  real(dp),allocatable::values(:,:)
  integer::i,selected,kind,first,last,column,pos
  real(dp)::real_positive
  logical::classifier,explicit_positive
  character(32)::method
  call require(self%configured(),'metric scorer is not configured')
  method=self%selected_method(model)
  classifier=matrix_model_classifier(model).or.search_classifier(model)
  if(outlier_supported(model))then
   call require((method=='predict'.or.method=='decision_function').and.outlier_method_supported(model,method), &
    'outlier scorer requires an available predict or decision_function')
  else if(.not.classifier)then
   call require(method=='predict','regressor scorer response_method must be predict')
  end if
  if(present(raw_response))then
   response=raw_response
  else if(matrix_registry(model))then
   response=matrix_model_response(model,x,trim(method))
  else if(method=='predict')then
   if(classifier)then
    response%values=reshape(real(search_labels(model,x),dp),[size(x,1),1])
   else
    response%values=reshape(search_regression(model,x),[size(x,1),1])
   end if
   response%vector_response=.true.
  else if(method=='predict_proba')then
   response%values=search_probabilities(model,x)
  else
   response%values=search_decisions(model,x);response%vector_response=size(response%values,2)==1
  end if
  if(.not.classifier)return
  if(.not.allocated(response%array_classes).and..not.allocated(response%classes)) &
   response%array_classes=search_classes(model)
  explicit_positive=self%kwargs%find('pos_label')>0;pos=0
  if(explicit_positive)then
   positive=self%kwargs%get('pos_label')
   explicit_positive=positive%kind/=5
  end if
  if(allocated(response%array_classes))then
   call require(size(response%array_classes)>0,'scorer classifier classes are empty')
   kind=2;if(size(response%array_classes)<=2)kind=1
   first=response%array_classes(1);last=response%array_classes(size(response%array_classes))
   if(explicit_positive)then
    select case(positive%kind)
    case(1)
     real_positive=positive%as_real()
     call require(ieee_is_finite(real_positive),'scorer positive label is nonfinite')
     call require(real_positive>=-real(huge(1),dp)-1.and.real_positive<=real(huge(1),dp), &
      'scorer positive label is outside integer range')
     call require(real_positive==anint(real_positive),'scorer positive label is absent from integer classes')
     pos=int(real_positive)
    case(2);pos=positive%as_integer()
    case(3);pos=merge(1,0,positive%as_logical())
    case default;call require(.false.,'scorer positive label is absent from integer classes')
    end select
    call require(any(response%array_classes==pos),'scorer positive label is absent from fitted classes')
    last=pos
   end if
   column=label_index(response%array_classes,last)
  else
   call list_metadata(response%classes,kind,first,last,column)
   if(explicit_positive.and.(kind==1.or.kind==2)) &
    call require(.false.,'Source class-list metadata cannot validate an explicit positive label')
  end if
  if(method=='predict_proba')then
   if(kind==1)then
    call require(allocated(response%values),'binary class-list probability response is not an array')
    call require(size(response%values,2)>=2,'binary probability response needs two columns')
    call require(column>0.and.column<=size(response%values,2),'positive probability column is absent')
    values=response%values(:,column:column);call move_alloc(values,response%values)
    response%vector_response=.true.
   else if(kind==3.and.allocated(response%outputs))then
    allocate(response%values(size(x,1),size(response%outputs)))
    do i=1,size(response%outputs)
     response%values(:,i)=response%outputs(i)%values(:,size(response%outputs(i)%values,2))
    end do
    deallocate(response%outputs);response%vector_response=.false.
   end if
  else if(method=='decision_function'.and.kind==1)then
   if(last==first)response%values=-response%values
  end if
 end function
 real(dp) function score_matrix(self,model,x,y,sample_weight) result(value)
  class(metric_scorer),intent(in)::self
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  type(metric_response)::response
  response=response_values(self,model,x)
  value=self%sign*self%func(y,response,self%kwargs,sample_weight)
 end function
 real(dp) function score_real(self,model,x,y,sample_weight) result(value)
  class(metric_scorer),intent(in)::self
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:),y(:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=self%score(model,x,reshape(y,[size(y),1]),sample_weight)
 end function
 real(dp) function score_integer(self,model,x,y,sample_weight) result(value)
  class(metric_scorer),intent(in)::self
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  integer,intent(in)::y(:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=self%score(model,x,real(y,dp),sample_weight)
 end function
 real(dp) function score_integer_matrix(self,model,x,y,sample_weight) result(value)
  class(metric_scorer),intent(in)::self
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  integer,intent(in)::y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=self%score(model,x,real(y,dp),sample_weight)
 end function
 real(dp) function score_logical_matrix(self,model,x,y,sample_weight) result(value)
  class(metric_scorer),intent(in)::self
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  logical,intent(in)::y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=self%score(model,x,merge(1._dp,0._dp,y),sample_weight)
 end function
 function selected_method(self,model)result(method)
  class(metric_scorer),intent(in)::self
  class(*),intent(in)::model
  character(:),allocatable::method
  integer::i
  call require(self%configured(),'metric scorer is not configured')
  do i=1,size(self%methods)
   if(available(model,trim(self%methods(i))))then
    method=trim(self%methods(i));return
   end if
  end do
  call require(.false.,'estimator has none of the requested response methods')
 end function
 real(dp)function score_response_matrix(self,y,response,sample_weight)result(value)
  class(metric_scorer),intent(in)::self
  real(dp),intent(in)::y(:,:)
  type(metric_response),intent(in)::response
  real(dp),optional,intent(in)::sample_weight(:)
  call require(self%configured(),'metric scorer is not configured')
  value=self%sign*self%func(y,response,self%kwargs,sample_weight)
 end function
 real(dp)function score_response_real(self,y,response,sample_weight)result(value)
  class(metric_scorer),intent(in)::self
  real(dp),intent(in)::y(:)
  type(metric_response),intent(in)::response
  real(dp),optional,intent(in)::sample_weight(:)
  value=self%score_response(reshape(y,[size(y),1]),response,sample_weight)
 end function
 real(dp)function score_response_integer(self,y,response,sample_weight)result(value)
  class(metric_scorer),intent(in)::self
  integer,intent(in)::y(:)
  type(metric_response),intent(in)::response
  real(dp),optional,intent(in)::sample_weight(:)
  value=self%score_response(real(y,dp),response,sample_weight)
 end function
end module
