! sklearn 1.6.1 joint classifier fit/predict contracts (BSD reference).
! Cycle-free typed Pipeline bridges and response storage are MIT integration.
module sklearn_matrix_classification
 use sklearn_transformer_protocol,only:dense_transformer
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_bagging,only:bagging_classifier,bagging_has_decision
 use sklearn_discriminant_analysis,only:quadratic_discriminant_analysis
 use sklearn_common,only:dp,require,unique_labels
 use sklearn_sparse,only:csr_matrix
 use sklearn_sparse_base_dispatch,only:sparse_train_classifier,sparse_labels,sparse_probabilities,sparse_decisions
 use sklearn_response_storage,only:matrix_prediction
 use sklearn_multioutput,only:multioutput_probability,label_set
 use sklearn_neural_network,only:mlp_classifier
 use sklearn_neighbors,only:kneighbors_classifier,radius_neighbors_classifier,neighbor_probability
 use sklearn_dummy,only:dummy_classifier,dummy_probability
 use sklearn_tree,only:decision_tree_classifier,tree_probability
 use sklearn_ensemble,only:random_forest_classifier
 use sklearn_base_dispatch,only:base_supported,train_classifier,labels,base_classes,base_proba,base_decision, &
  probabilities,decisions
 use sklearn_naive_bayes,only:gaussian_nb,multinomial_nb
 use sklearn_sgd,only:sgd_classifier
 use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier
 use sklearn_ridge_classification,only:ridge_classifier
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_negative_inf
 implicit none
 private
 public::matrix_classifier_supported,matrix_classifier_method,fit_matrix_classifier,classifier_metadata
 public::classifier_matrix_response,classifier_integer_labels
 interface fit_matrix_classifier
  module procedure fit_matrix_classifier_dense,fit_matrix_classifier_csr
 end interface
 interface classifier_matrix_response
  module procedure classifier_matrix_response_dense,classifier_matrix_response_csr
 end interface
contains
 recursive logical function matrix_classifier_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.true.
  select type(model)
  class is(dense_transformer);ok=model%bridge_kind()==1
  type is(bagging_classifier)
  type is(mlp_classifier)
  type is(kneighbors_classifier)
  type is(radius_neighbors_classifier)
  type is(dummy_classifier)
  class is(ridge_classifier)
  class is(decision_tree_classifier)
  class is(random_forest_classifier)
  class default;ok=.false.
  end select
 end function
 recursive function classifier_integer_labels(y)result(values)
  real(dp),intent(in)::y(:,:)
  integer,allocatable::values(:,:)
  call require(all(ieee_is_finite(y)),'Pipeline classifier matrix targets must be finite')
  call require(all(y>=-real(huge(1),dp)-1).and.all(y<=real(huge(1),dp)), &
   'Pipeline classifier matrix target exceeds integer range')
  call require(all(y==anint(y)),'Pipeline classifier matrix targets must be integral')
  values=int(y)
 end function
 recursive subroutine fit_matrix_classifier_dense(model,x,y,sample_weight)
  class(*),intent(inout)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  integer,allocatable::target(:,:),classes(:)
  type(composition_matrix)::input
  call require(size(y,2)>0,'Pipeline classifier matrix has no outputs')
  target=classifier_integer_labels(y)
  select type(model)
  class is(dense_transformer)
   input%dense=x;call model%bridge_fit_classification_matrix(input,target,sample_weight)
  type is(bagging_classifier)
   call require(size(y,2)==1,'BaggingClassifier requires one output');call model%fit(x,target(:,1),sample_weight=sample_weight)
  type is(mlp_classifier)
   call require(.not.present(sample_weight),'MLP fit has no sample_weight in sklearn 1.6.1')
   if(size(y,2)>1)then
    classes=unique_labels(reshape(target,[size(target)]))
    call require(size(classes)<=2,'MLP does not accept multiclass-multioutput targets')
    target=merge(1,0,target/=0)
   end if
   call model%fit(x,target)
  type is(kneighbors_classifier)
   call require(.not.present(sample_weight),'KNeighborsClassifier fit has no sample_weight');call model%fit(x,target)
  type is(radius_neighbors_classifier)
   call require(.not.present(sample_weight),'RadiusNeighborsClassifier fit has no sample_weight');call model%fit(x,target)
  type is(dummy_classifier);call model%fit(x,target,sample_weight)
  class is(ridge_classifier);call model%fit(x,target,sample_weight)
  class is(decision_tree_classifier);call model%fit(x,target,sample_weight)
  class is(random_forest_classifier);call model%fit(x,target,sample_weight)
  class default
   call require(base_supported(model,.true.),'Pipeline classifier has no matrix fit bridge')
   call require(size(y,2)==1,'Pipeline vector classifier requires a single output')
   call train_classifier(model,x,target(:,1),sample_weight)
  end select
 end subroutine
 recursive function classifier_metadata(model)result(response)
  class(*),intent(in)::model
  type(matrix_prediction)::response
  integer::j
  select type(model)
  class is(dense_transformer);response=model%bridge_metadata()
  type is(bagging_classifier)
   response%vector_response=.true.
   if(allocated(model%classes_))response%array_classes=model%classes_
  type is(mlp_classifier)
   if(allocated(model%classes_))response%array_classes=model%classes_
   response%vector_response=.not.model%multilabel_
  type is(kneighbors_classifier)
   response%vector_response=.not.model%outputs_2d_
   if(model%outputs_2d_)then
    if(allocated(model%classes_multi_))response%classes=model%classes_multi_
   else
    if(allocated(model%classes_))response%array_classes=model%classes_
   end if
  type is(radius_neighbors_classifier)
   response%vector_response=.not.model%outputs_2d_
   if(model%outputs_2d_)then
    if(allocated(model%classes_multi_))response%classes=model%classes_multi_
   else
    if(allocated(model%classes_))response%array_classes=model%classes_
   end if
  type is(dummy_classifier)
   response%vector_response=model%n_outputs_==1
   if(allocated(model%distributions_))then
    if(model%n_outputs_==1)then
     response%array_classes=model%distributions_(1)%classes
    else
     allocate(response%classes(model%n_outputs_))
     do j=1,model%n_outputs_
      response%classes(j)%values=model%distributions_(j)%classes
     end do
    end if
   end if
  class is(decision_tree_classifier)
   response%vector_response=model%n_outputs_==1
   if(model%n_outputs_==1)then
    if(allocated(model%classes_))response%array_classes=model%classes_
   else
    if(allocated(model%classes_multi_))response%classes=model%classes_multi_
   end if
  class is(ridge_classifier)
   if(allocated(model%classes_))response%array_classes=model%classes_
   response%vector_response=.not.model%multilabel_
  class is(random_forest_classifier)
   response%vector_response=model%n_outputs_==1
   if(model%n_outputs_==1)then
    if(allocated(model%classes_))response%array_classes=model%classes_
   else
    if(allocated(model%classes_multi_))response%classes=model%classes_multi_
   end if
  class default
   response%array_classes=base_classes(model);response%vector_response=.true.
  end select
 end function
 recursive logical function matrix_classifier_method(model,method)result(ok)
  class(*),intent(in)::model
  character(*),intent(in)::method
  ok=.false.
  select type(model)
  class is(dense_transformer)
   ok=model%bridge_kind()==1.and.model%bridge_supports(method);return
  type is(bagging_classifier)
   ok=any(method==[character(20)::'predict','predict_proba','predict_log_proba'])
   if(method=='decision_function')ok=bagging_has_decision(model)
   return
  end select
  if(method=='predict')then
   ok=matrix_classifier_supported(model).or.base_supported(model,.true.);return
  end if
  if(method=='decision_function')then
   ok=base_decision(model);return
  end if
  if(method/='predict_proba'.and.method/='predict_log_proba')return
  ok=matrix_classifier_supported(model).or.base_proba(model)
  select type(model)
  type is(kneighbors_classifier);ok=method=='predict_proba'
  type is(radius_neighbors_classifier);ok=method=='predict_proba'
  type is(hist_gradient_boosting_classifier)
   if(method=='predict_log_proba')ok=.false.
  class is(ridge_classifier);ok=.false.
  end select
 end function
 recursive subroutine log_values(values)
  real(dp),intent(inout)::values(:,:)
  integer::i,j
  do j=1,size(values,2)
   do i=1,size(values,1)
    if(ieee_is_nan(values(i,j)))then
     values(i,j)=ieee_value(0._dp,ieee_quiet_nan)
    else if(values(i,j)<0)then
     values(i,j)=ieee_value(0._dp,ieee_quiet_nan)
    else if(values(i,j)==0)then
     values(i,j)=ieee_value(0._dp,ieee_negative_inf)
    else
     values(i,j)=log(values(i,j))
    end if
   end do
  end do
 end subroutine
 recursive function classifier_matrix_response_dense(model,x,method)result(response)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  character(*),intent(in)::method
  type(matrix_prediction)::response
  type(tree_probability),allocatable::tree_prob(:)
  type(neighbor_probability),allocatable::neighbor_prob(:)
  type(dummy_probability),allocatable::dummy_prob(:)
  integer::j
  type(composition_matrix)::input
  call require(matrix_classifier_method(model,method),'Pipeline classifier lacks requested response method')
  response=classifier_metadata(model)
  select type(model)
  class is(dense_transformer)
   input%dense=x;response=model%bridge_response_readonly(input,method);return
  type is(bagging_classifier)
   select case(method)
   case('predict');response%values=reshape(real(model%predict(x),dp),[size(x,1),1])
   case('predict_proba');response%values=model%predict_proba(x);response%vector_response=.false.
   case('predict_log_proba');response%values=model%predict_log_proba(x);response%vector_response=.false.
   case('decision_function');response%values=model%decision_function(x);response%vector_response=size(response%values,2)==1
   end select
   return
  end select
  if(method=='predict')then
   select type(model)
   type is(mlp_classifier)
    if(model%multilabel_)then
     response%values=real(model%predict_indicator(x),dp)
    else
     response%values=reshape(real(model%predict(x),dp),[size(x,1),1])
    end if
   type is(kneighbors_classifier);response%values=real(model%predict_matrix(x),dp)
   type is(radius_neighbors_classifier);response%values=real(model%predict_matrix(x),dp)
   type is(dummy_classifier);response%values=real(model%predict_multi(x),dp)
   class is(ridge_classifier);response%values=real(model%predict_matrix(x),dp)
   class is(decision_tree_classifier);response%values=real(model%predict_multi(x),dp)
   class is(random_forest_classifier);response%values=real(model%predict_multi(x),dp)
   class default;response%values=reshape(real(labels(model,x),dp),[size(x,1),1])
   end select
   return
  end if
  if(method=='decision_function')then
   select type(model)
   class is(ridge_classifier);response%values=model%decision_function(x)
   class default;response%values=decisions(model,x)
   end select
   response%vector_response=size(response%values,2)==1;return
  end if
  response%vector_response=.false.
  select type(model)
  type is(mlp_classifier)
   if(method=='predict_log_proba')then
    response%values=model%predict_log_proba(x)
   else
    response%values=model%predict_proba(x)
   end if
   return
  type is(kneighbors_classifier)
   if(model%outputs_2d_)then
    neighbor_prob=model%predict_proba_multioutput(x)
   else
    response%values=model%predict_proba(x)
   end if
  type is(radius_neighbors_classifier)
   if(model%outputs_2d_)then
    neighbor_prob=model%predict_proba_multioutput(x)
   else
    response%values=model%predict_proba(x)
   end if
  type is(dummy_classifier)
   if(model%n_outputs_==1)then
    response%values=model%predict_proba(x)
   else
    dummy_prob=model%predict_proba_multi(x);allocate(response%outputs(size(dummy_prob)))
    do j=1,size(dummy_prob)
     response%outputs(j)%values=dummy_prob(j)%values;response%outputs(j)%classes=model%distributions_(j)%classes
    end do
   end if
  class is(decision_tree_classifier)
   if(model%n_outputs_==1)then
    response%values=model%predict_proba(x)
   else
    tree_prob=model%predict_proba_multi(x)
   end if
  class is(random_forest_classifier)
   if(model%n_outputs_==1)then
    response%values=model%predict_proba(x)
   else
    tree_prob=model%predict_proba_multi(x)
   end if
  class default
   if(method=='predict_log_proba')then
    select type(model)
    class is(quadratic_discriminant_analysis);response%values=model%predict_log_proba(x);return
    type is(gaussian_nb);response%values=model%predict_log_proba(x);return
    class is(multinomial_nb);response%values=model%predict_log_proba(x);return
    type is(sgd_classifier);response%values=model%predict_log_proba(x);return
    end select
   end if
   response%values=probabilities(model,x)
  end select
  if(allocated(neighbor_prob))then
   allocate(response%outputs(size(neighbor_prob)))
   do j=1,size(neighbor_prob)
    response%outputs(j)%values=neighbor_prob(j)%values;response%outputs(j)%classes=neighbor_prob(j)%classes
   end do
  end if
  if(allocated(tree_prob))then
   allocate(response%outputs(size(tree_prob)))
   do j=1,size(tree_prob)
    response%outputs(j)%values=tree_prob(j)%values;response%outputs(j)%classes=response%classes(j)%values
   end do
  end if
  if(method=='predict_log_proba')then
   if(allocated(response%values))call log_values(response%values)
   if(allocated(response%outputs))then
    do j=1,size(response%outputs)
     call log_values(response%outputs(j)%values)
    end do
   end if
  end if
 end function
 recursive subroutine fit_matrix_classifier_csr(model,x,y,sample_weight)
  class(*),intent(inout)::model
  type(csr_matrix),intent(in)::x
  real(dp),intent(in)::y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  integer,allocatable::target(:,:),classes(:)
  type(composition_matrix)::input
  call require(size(y,2)>0,'Pipeline classifier matrix has no outputs')
  target=classifier_integer_labels(y)
  select type(model)
  class is(dense_transformer)
   input%sparse=x;call model%bridge_fit_classification_matrix(input,target,sample_weight)
  type is(bagging_classifier)
   call require(size(y,2)==1,'BaggingClassifier requires one output');call model%fit(x,target(:,1),sample_weight=sample_weight)
  class is(ridge_classifier);call model%fit(x,target,sample_weight)
  class is(decision_tree_classifier);call model%fit(x,target,sample_weight)
  class is(random_forest_classifier);call model%fit(x,target,sample_weight)
  type is(mlp_classifier)
   call require(.not.present(sample_weight),'MLP fit has no sample_weight in sklearn 1.6.1')
   if(size(y,2)>1)then
    classes=unique_labels(reshape(target,[size(target)]))
    call require(size(classes)<=2,'MLP does not accept multiclass-multioutput targets')
    target=merge(1,0,target/=0)
   end if
   call model%fit(x,target)
  type is(kneighbors_classifier)
   call require(.not.present(sample_weight),'KNeighborsClassifier fit has no sample_weight');call model%fit(x,target)
  type is(radius_neighbors_classifier)
   call require(.not.present(sample_weight),'RadiusNeighborsClassifier fit has no sample_weight');call model%fit(x,target)
  type is(dummy_classifier);call model%fit(x,target,sample_weight)
  class default
   call require(base_supported(model,.true.),'Pipeline classifier has no matrix fit bridge')
   call require(size(y,2)==1,'Pipeline vector classifier requires a single output')
   call sparse_train_classifier(model,x,target(:,1),sample_weight)
  end select
 end subroutine
 recursive function classifier_matrix_response_csr(model,x,method)result(response)
  class(*),intent(in)::model
  type(csr_matrix),intent(in)::x
  character(*),intent(in)::method
  type(matrix_prediction)::response
  type(tree_probability),allocatable::tree_prob(:)
  type(neighbor_probability),allocatable::neighbor_prob(:)
  type(dummy_probability),allocatable::dummy_prob(:)
  integer::j
  type(composition_matrix)::input
  call require(matrix_classifier_method(model,method),'Pipeline classifier lacks requested response method')
  response=classifier_metadata(model)
  select type(model)
  class is(dense_transformer)
   input%sparse=x;response=model%bridge_response_readonly(input,method);return
  type is(bagging_classifier)
   select case(method)
   case('predict');response%values=reshape(real(model%predict(x),dp),[x%n_rows,1])
   case('predict_proba');response%values=model%predict_proba(x);response%vector_response=.false.
   case('predict_log_proba');response%values=model%predict_log_proba(x);response%vector_response=.false.
   case('decision_function');response%values=model%decision_function(x);response%vector_response=size(response%values,2)==1
   end select
   return
  end select
  if(method=='predict')then
   select type(model)
   type is(mlp_classifier)
    if(model%multilabel_)then
     response%values=real(model%predict_indicator(x),dp)
    else
     response%values=reshape(real(model%predict(x),dp),[x%n_rows,1])
    end if
   type is(kneighbors_classifier)
   block
    type(kneighbors_classifier)::copy
    copy=model;response%values=real(copy%predict_matrix(x),dp)
   end block
   type is(radius_neighbors_classifier)
   block
    type(radius_neighbors_classifier)::copy
    copy=model;response%values=real(copy%predict_matrix(x),dp)
   end block
   type is(dummy_classifier);response%values=real(model%predict_multi(x),dp)
   class is(ridge_classifier);response%values=real(model%predict_matrix(x),dp)
   class is(decision_tree_classifier);response%values=real(model%predict_multi(x),dp)
   class is(random_forest_classifier);response%values=real(model%predict_multi(x),dp)
   class default;response%values=reshape(real(sparse_labels(model,x),dp),[x%n_rows,1])
   end select
   return
  end if
  if(method=='decision_function')then
   select type(model)
   class is(ridge_classifier);response%values=model%decision_function(x)
   class default;response%values=sparse_decisions(model,x)
   end select
   response%vector_response=size(response%values,2)==1;return
  end if
  response%vector_response=.false.
  select type(model)
  type is(mlp_classifier)
   if(method=='predict_log_proba')then
    response%values=model%predict_log_proba(x)
   else
    response%values=model%predict_proba(x)
   end if
   return
  type is(kneighbors_classifier)
   block
    type(kneighbors_classifier)::copy
    copy=model
    if(copy%outputs_2d_)then
     neighbor_prob=copy%predict_proba_multioutput(x)
    else
     response%values=copy%predict_proba(x)
    end if
   end block
  type is(radius_neighbors_classifier)
   block
    type(radius_neighbors_classifier)::copy
    copy=model
    if(copy%outputs_2d_)then
     neighbor_prob=copy%predict_proba_multioutput(x)
    else
     response%values=copy%predict_proba(x)
    end if
   end block
  type is(dummy_classifier)
   if(model%n_outputs_==1)then
    response%values=model%predict_proba(x)
   else
    dummy_prob=model%predict_proba_multi(x);allocate(response%outputs(size(dummy_prob)))
    do j=1,size(dummy_prob)
     response%outputs(j)%values=dummy_prob(j)%values;response%outputs(j)%classes=model%distributions_(j)%classes
    end do
   end if
  class is(decision_tree_classifier)
   if(model%n_outputs_==1)then
    response%values=model%predict_proba(x)
   else
    tree_prob=model%predict_proba_multi(x)
   end if
  class is(random_forest_classifier)
   if(model%n_outputs_==1)then
    response%values=model%predict_proba(x)
   else
    tree_prob=model%predict_proba_multi(x)
   end if
  class default
   if(method=='predict_log_proba')then
    select type(model)
    class is(multinomial_nb);response%values=model%predict_log_proba(x);return
    type is(sgd_classifier);response%values=model%predict_log_proba(x);return
    end select
   end if
   response%values=sparse_probabilities(model,x)
  end select
  if(allocated(neighbor_prob))then
   allocate(response%outputs(size(neighbor_prob)))
   do j=1,size(neighbor_prob)
    response%outputs(j)%values=neighbor_prob(j)%values;response%outputs(j)%classes=neighbor_prob(j)%classes
   end do
  end if
  if(allocated(tree_prob))then
   allocate(response%outputs(size(tree_prob)))
   do j=1,size(tree_prob)
    response%outputs(j)%values=tree_prob(j)%values;response%outputs(j)%classes=response%classes(j)%values
   end do
  end if
  if(method=='predict_log_proba')then
   if(allocated(response%values))call log_values(response%values)
   if(allocated(response%outputs))then
    do j=1,size(response%outputs)
     call log_values(response%outputs(j)%values)
    end do
   end if
  end if
 end function
end module
