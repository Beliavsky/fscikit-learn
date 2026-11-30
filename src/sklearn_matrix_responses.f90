! sklearn 1.6.1 _scorer.py/_response.py matrix response processing (BSD).
! Native model registry and typed response storage are MIT integration.
module sklearn_matrix_responses
 use sklearn_common,only:dp,require,label_index
 use sklearn_metrics,only:roc_auc_score,average_precision_score,log_loss,brier_score_loss,top_k_accuracy_score
 use sklearn_base_dispatch,only:base_decision,base_supported,base_classes,decisions,probabilities
 use sklearn_matrix_models,only:matrix_model_response,matrix_prediction
 use sklearn_pipeline,only:pipeline
 use sklearn_neighbors,only:kneighbors_classifier,radius_neighbors_classifier
 use sklearn_dummy,only:dummy_classifier
 use sklearn_neural_network,only:mlp_classifier
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_multioutput,only:multi_output_classifier,classifier_chain,multioutput_probability,label_set
 use sklearn_tree,only:decision_tree_classifier,tree_probability
 use sklearn_ensemble,only:random_forest_classifier
 implicit none
 private
 public::matrix_response_score,is_matrix_response_scorer
 public::list_metadata
contains
 logical function is_matrix_response_scorer(name) result(value)
  character(*),intent(in)::name
  select case(name)
  case('roc_auc','average_precision','neg_log_loss','neg_brier_score','top_k_accuracy', &
   'roc_auc_ovo','roc_auc_ovo_weighted','roc_auc_ovr','roc_auc_ovr_weighted');value=.true.
  case default;value=.false.
  end select
 end function
 subroutine list_metadata(labels,kind,first,last,column)
  type(label_set),intent(in)::labels(:)
  integer,intent(out)::kind,first,last,column
  integer::i,j,width,second,item
  logical::rectangular,third
  call require(size(labels)>0,'matrix classifier classes are empty')
  call require(allocated(labels(1)%values),'matrix classifier classes are unallocated')
  width=size(labels(1)%values)
  call require(width>0,'matrix classifier classes are empty')
  rectangular=.true.;third=.false.;first=labels(1)%values(1);second=first
  do i=1,size(labels)
   call require(allocated(labels(i)%values),'matrix classifier classes are unallocated')
   call require(size(labels(i)%values)>0,'matrix classifier classes are empty')
   rectangular=rectangular.and.size(labels(i)%values)==width
   do j=1,size(labels(i)%values)
    item=labels(i)%values(j)
    if(item==first.or.item==second) cycle
    if(second==first) then
     second=item
    else
     third=.true.
    end if
   end do
  end do
  kind=4;column=0;last=labels(size(labels))%values(1)
  if(.not.rectangular) return
  if(width>1) then
   if(.not.third) kind=3 ! type_of_target(classes_) == multilabel-indicator
  else
   kind=1;if(third) kind=2
   do i=1,size(labels)
    if(labels(i)%values(1)==last) then
     column=i;exit
    end if
   end do
  end if
 end subroutine
 recursive function matrix_response(model,x,name,vector) result(response)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  character(*),intent(in)::name
  logical,intent(out)::vector
  real(dp),allocatable::response(:,:)
  type(multioutput_probability),allocatable::prob(:)
  type(tree_probability),allocatable::tree_prob(:)
  type(matrix_prediction)::native_response
  type(label_set),allocatable::dummy_classes(:)
  integer::kind,first,last,column,i
  logical::prefer_decision,decision,list
  select type(model)
  type is(pipeline)
   response=matrix_response(model%steps(size(model%steps))%model,model%transform_prefix(x),name,vector)
   return
  end select
  vector=.false.;decision=.false.;list=.true.;column=0
  prefer_decision=name=='roc_auc'.or.name=='average_precision'.or.name=='top_k_accuracy'
  select type(model)
  type is(mlp_classifier)
   list=.false.;call vector_metadata(model%classes_,name,kind,first,last,column)
  type is(kneighbors_classifier)
   if(model%outputs_2d_) then
    call require(allocated(model%classes_multi_),'neighbor classifier is not fitted')
    call list_metadata(model%classes_multi_,kind,first,last,column)
   else
    list=.false.;call vector_metadata(model%classes_,name,kind,first,last,column)
   end if
  type is(radius_neighbors_classifier)
   if(model%outputs_2d_) then
    call require(allocated(model%classes_multi_),'neighbor classifier is not fitted')
    call list_metadata(model%classes_multi_,kind,first,last,column)
   else
    list=.false.;call vector_metadata(model%classes_,name,kind,first,last,column)
   end if
  type is(dummy_classifier)
   if(model%n_outputs_==1) then
    list=.false.;call vector_metadata(model%classes_,name,kind,first,last,column)
   else
    call require(allocated(model%distributions_),'dummy classifier is not fitted')
    allocate(dummy_classes(size(model%distributions_)))
    do i=1,size(dummy_classes)
     dummy_classes(i)%values=model%distributions_(i)%classes
    end do
    call list_metadata(dummy_classes,kind,first,last,column)
   end if
  type is(multi_output_classifier)
   call require(allocated(model%classes_),'multioutput classifier is not fitted')
   call list_metadata(model%classes_,kind,first,last,column)
  type is(classifier_chain)
   call require(allocated(model%classes_).and.allocated(model%estimators_),'classifier chain is not fitted')
   call list_metadata(model%classes_,kind,first,last,column)
   call require(size(model%estimators_)>0,'classifier chain is empty')
   call require(allocated(model%estimators_(1)%estimator_),'classifier chain base is unallocated')
   decision=prefer_decision.and.base_decision(model%estimators_(1)%estimator_)
  class is(decision_tree_classifier)
   if(model%n_outputs_==1) then
    list=.false.;call vector_metadata(model%classes_,name,kind,first,last,column)
   else
    call require(allocated(model%classes_multi_),'tree classifier is not fitted')
    call list_metadata(model%classes_multi_,kind,first,last,column)
   end if
  class is(random_forest_classifier)
   if(model%n_outputs_==1) then
    list=.false.;call vector_metadata(model%classes_,name,kind,first,last,column)
   else
    call require(allocated(model%classes_multi_),'forest classifier is not fitted')
    call list_metadata(model%classes_multi_,kind,first,last,column)
   end if
  type is(one_vs_rest_classifier)
   list=.false.
   call require(allocated(model%classes_).and.allocated(model%estimators_),'OVR classifier is not fitted')
   call require(size(model%classes_)>0.and.size(model%estimators_)>0,'OVR classifier is empty')
   kind=2;if(size(model%classes_)<=2) kind=1
   first=model%classes_(1);last=model%classes_(size(model%classes_))
   if(name=='average_precision') then
    call require(any(model%classes_==1),'average_precision positive label 1 is absent from fitted classes')
    last=1
   end if
   column=label_index(model%classes_,last)
   if(prefer_decision) then
    if(model%estimators_(1)%constant_) then
     decision=.true.
    else
     call require(allocated(model%estimators_(1)%estimator_),'OVR classifier base is unallocated')
     decision=base_decision(model%estimators_(1)%estimator_)
    end if
   end if
  class default
   call require(base_supported(model,.true.),'matrix response scorer requires a supported classifier')
   list=.false.
   block
    integer,allocatable::native_classes(:)
    native_classes=base_classes(model)
    call vector_metadata(native_classes,name,kind,first,last,column)
   end block
   decision=prefer_decision.and.base_decision(model)
  end select
  if(name=='average_precision'.and.list.and.(kind==1.or.kind==2)) &
   call require(.false.,'Source class-list metadata cannot validate an explicit positive label')
  select type(model)
  type is(mlp_classifier)
   response=model%predict_proba(x)
  type is(kneighbors_classifier)
   native_response=matrix_model_response(model,x,'predict_proba')
   if(allocated(native_response%outputs)) then
    call require(kind==3,'Source classifier probability list is not compressed for this metadata')
    allocate(response(size(x,1),size(native_response%outputs)))
    do i=1,size(native_response%outputs)
     response(:,i)=native_response%outputs(i)%values(:,size(native_response%outputs(i)%values,2))
    end do
   else
    response=native_response%values
   end if
  type is(radius_neighbors_classifier)
   native_response=matrix_model_response(model,x,'predict_proba')
   if(allocated(native_response%outputs)) then
    call require(kind==3,'Source classifier probability list is not compressed for this metadata')
    allocate(response(size(x,1),size(native_response%outputs)))
    do i=1,size(native_response%outputs)
     response(:,i)=native_response%outputs(i)%values(:,size(native_response%outputs(i)%values,2))
    end do
   else
    response=native_response%values
   end if
  type is(dummy_classifier)
   native_response=matrix_model_response(model,x,'predict_proba')
   if(allocated(native_response%outputs)) then
    call require(kind==3,'Source classifier probability list is not compressed for this metadata')
    allocate(response(size(x,1),size(native_response%outputs)))
    do i=1,size(native_response%outputs)
     response(:,i)=native_response%outputs(i)%values(:,size(native_response%outputs(i)%values,2))
    end do
   else
    response=native_response%values
   end if
  type is(multi_output_classifier)
   call require(kind==3,'Source probability list is not compressed for this class metadata')
   prob=model%predict_proba(x)
   allocate(response(size(x,1),size(prob)))
   do i=1,size(prob)
    response(:,i)=prob(i)%values(:,size(prob(i)%values,2))
   end do
  type is(classifier_chain)
   if(decision) then
    response=model%decision_function(x)
   else
    response=model%predict_proba(x)
   end if
  class is(decision_tree_classifier)
   if(model%n_outputs_==1) then
    response=model%predict_proba(x)
   else
    call require(kind==3,'Source tree probability list is not compressed for this class metadata')
    tree_prob=model%predict_proba_multi(x);allocate(response(size(x,1),size(tree_prob)))
    do i=1,size(tree_prob)
     response(:,i)=tree_prob(i)%values(:,size(tree_prob(i)%values,2))
    end do
   end if
  class is(random_forest_classifier)
   if(model%n_outputs_==1) then
    response=model%predict_proba(x)
   else
    call require(kind==3,'Source forest probability list is not compressed for this class metadata')
    tree_prob=model%predict_proba_multi(x);allocate(response(size(x,1),size(tree_prob)))
    do i=1,size(tree_prob)
     response(:,i)=tree_prob(i)%values(:,size(tree_prob(i)%values,2))
    end do
   end if
  type is(one_vs_rest_classifier)
   if(decision) then
    response=model%decision_function(x)
   else
    response=model%predict_proba(x)
   end if
  class default
   if(decision)then
    response=decisions(model,x)
   else
    response=probabilities(model,x)
   end if
  end select
  if(kind==1) then
   if(decision) then
    if(last==first) response=-response
   else
    call require(size(response,2)>=2,'binary probability response needs two columns')
    call require(column>0.and.column<=size(response,2),'binary probability response class column is absent')
    response=response(:,column:column);vector=.true.
   end if
  end if
 end function
 subroutine vector_metadata(classes,name,kind,first,last,column)
  integer,allocatable,intent(in)::classes(:)
  character(*),intent(in)::name
  integer,intent(out)::kind,first,last,column
  call require(allocated(classes),'matrix classifier is not fitted')
  call require(size(classes)>0,'matrix classifier classes are empty')
  kind=2;if(size(classes)<=2) kind=1
  first=classes(1);last=classes(size(classes))
  if(name=='average_precision') then
   call require(any(classes==1),'average_precision positive label 1 is absent from fitted classes')
   last=1
  end if
  column=label_index(classes,last)
 end subroutine
 real(dp) function matrix_response_score(model,x,name,y,sample_weight) result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  character(*),intent(in)::name
  integer,intent(in)::y(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  real(dp),allocatable::response(:,:)
  logical::vector
  character(8)::average,method
  response=matrix_response(model,x,name,vector);value=0
  select case(name)
  case('neg_log_loss')
   if(vector) then
    value=-log_loss(y,response(:,1),sample_weight=sample_weight)
   else
    value=-log_loss(y,response,sample_weight=sample_weight)
   end if
  case('neg_brier_score')
   call require(size(y,2)==1.and.size(response,2)==1,'Brier score requires binary vector targets and responses')
   value=-brier_score_loss(y(:,1),response(:,1),sample_weight=sample_weight)
  case('top_k_accuracy')
   call require(size(y,2)==1,'top-k does not support multilabel targets')
   if(vector) then
    value=top_k_accuracy_score(y(:,1),response(:,1),sample_weight=sample_weight)
   else
    value=top_k_accuracy_score(y(:,1),response,sample_weight=sample_weight)
   end if
  case('average_precision')
   if(vector) call require(size(y,2)==1,'multilabel average precision requires a matrix response')
   value=average_precision_score(y,response,sample_weight=sample_weight)
  case default
   call require(is_matrix_response_scorer(name),'unknown matrix response scorer')
   if(vector) call require(size(y,2)==1,'multilabel ROC AUC requires a matrix response')
   average='macro';if(index(name,'weighted')>0) average='weighted'
   method='raise'
   if(index(name,'ovo')>0) method='ovo'
   if(index(name,'ovr')>0) method='ovr'
   value=roc_auc_score(y,response,average=trim(average),sample_weight=sample_weight,multi_class=trim(method))
  end select
 end function
end module
