! Native matrix prediction scorer adapter; sklearn 1.6.1 scorer/metric semantics (BSD).
! Explicit Fortran model and target bindings are MIT integration.
module sklearn_matrix_scorers
 use sklearn_common,only:dp,require
 use sklearn_named_metrics,only:known_scorer,is_regression_scorer,named_label_score
 use sklearn_metrics
 use sklearn_matrix_responses,only:is_matrix_response_scorer,matrix_response_score
 use sklearn_multiclass,only:one_vs_rest_classifier
 use sklearn_multioutput,only:multi_output_classifier,classifier_chain,multi_output_regressor,regressor_chain
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 private
 public::native_matrix_score
contains
 function matrix_labels(y) result(labels)
  real(dp),intent(in)::y(:,:)
  integer,allocatable::labels(:,:)
  call require(all(ieee_is_finite(y)),'matrix classification labels must be finite')
  call require(all(y>=-real(huge(1),dp)-1).and.all(y<=real(huge(1),dp)),'matrix labels outside integer range')
  call require(all(y==anint(y)),'classification scorer requires integral matrix labels')
  labels=int(y)
 end function
 real(dp) function native_matrix_score(model,x,scoring,y,sample_weight) result(value)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:),y(:,:)
  character(*),intent(in)::scoring
  real(dp),optional,intent(in)::sample_weight(:)
  real(dp),allocatable::prediction(:,:)
  integer,allocatable::observed(:,:),predicted(:,:)
  value=0
  call require(known_scorer(scoring),'unknown matrix scorer')
  call require(size(y,1)>0.and.size(y,2)>0.and.size(x,1)==size(y,1),'matrix scorer target shape mismatch')
  if(is_matrix_response_scorer(scoring)) then
   observed=matrix_labels(y)
   value=matrix_response_score(model,x,scoring,observed,sample_weight)
   return
  end if
  select type(model)
  type is(multi_output_regressor);prediction=model%predict(x)
  type is(regressor_chain);prediction=model%predict(x)
  type is(multi_output_classifier);predicted=model%predict(x);prediction=real(predicted,dp)
  type is(classifier_chain);predicted=model%predict(x);prediction=real(predicted,dp)
  type is(one_vs_rest_classifier)
   if(model%multilabel_) then
    predicted=model%predict_indicator(x)
   else
    predicted=reshape(model%predict(x),[size(x,1),1])
   end if
   prediction=real(predicted,dp)
  class default;call require(.false.,'model has no bound matrix prediction scorer adapter')
  end select
  if(is_regression_scorer(scoring)) then
   select case(scoring)
   case('d2_absolute_error_score')
    value=d2_absolute_error_score(y,prediction,sample_weight=sample_weight)
   case('explained_variance')
    value=explained_variance_score(y,prediction,sample_weight=sample_weight)
   case('neg_max_error')
    call require(.not.present(sample_weight),'max_error does not accept sample_weight')
    value=-max_error(y,prediction)
   case('neg_mean_absolute_error')
    value=-mean_absolute_error(y,prediction,sample_weight=sample_weight)
   case('neg_mean_absolute_percentage_error')
    value=-mean_absolute_percentage_error(y,prediction,sample_weight=sample_weight)
   case('neg_mean_gamma_deviance')
    value=-mean_gamma_deviance(y,prediction,sample_weight=sample_weight)
   case('neg_mean_poisson_deviance')
    value=-mean_poisson_deviance(y,prediction,sample_weight=sample_weight)
   case('neg_mean_squared_error')
    value=-mean_squared_error(y,prediction,sample_weight=sample_weight)
   case('neg_mean_squared_log_error')
    value=-mean_squared_log_error(y,prediction,sample_weight=sample_weight)
   case('neg_median_absolute_error')
    value=-median_absolute_error(y,prediction,sample_weight=sample_weight)
   case('neg_root_mean_squared_error')
    value=-root_mean_squared_error(y,prediction,sample_weight=sample_weight)
   case('neg_root_mean_squared_log_error')
    value=-root_mean_squared_log_error(y,prediction,sample_weight=sample_weight)
   case('r2')
    value=r2_score(y,prediction,sample_weight=sample_weight)
   end select
   return
  end if
  observed=matrix_labels(y)
  if(.not.allocated(predicted)) predicted=matrix_labels(prediction)
  select case(scoring)
  case('accuracy');value=accuracy_score(observed,predicted,sample_weight=sample_weight)
  case('balanced_accuracy');value=balanced_accuracy_score(observed,predicted,sample_weight=sample_weight)
  case('f1');value=f1_score(observed,predicted,sample_weight=sample_weight,average='binary')
  case('f1_macro');value=f1_score(observed,predicted,sample_weight=sample_weight,average='macro')
  case('f1_micro');value=f1_score(observed,predicted,sample_weight=sample_weight,average='micro')
  case('f1_samples');value=f1_score(observed,predicted,sample_weight=sample_weight,average='samples')
  case('f1_weighted');value=f1_score(observed,predicted,sample_weight=sample_weight,average='weighted')
  case('jaccard');value=jaccard_score(observed,predicted,sample_weight=sample_weight,average='binary')
  case('jaccard_macro');value=jaccard_score(observed,predicted,sample_weight=sample_weight,average='macro')
  case('jaccard_micro');value=jaccard_score(observed,predicted,sample_weight=sample_weight,average='micro')
  case('jaccard_samples');value=jaccard_score(observed,predicted,sample_weight=sample_weight,average='samples')
  case('jaccard_weighted');value=jaccard_score(observed,predicted,sample_weight=sample_weight,average='weighted')
  case('matthews_corrcoef');value=matthews_corrcoef(observed,predicted,sample_weight=sample_weight)
  case('precision');value=precision_score(observed,predicted,sample_weight=sample_weight,average='binary')
  case('precision_macro');value=precision_score(observed,predicted,sample_weight=sample_weight,average='macro')
  case('precision_micro');value=precision_score(observed,predicted,sample_weight=sample_weight,average='micro')
  case('precision_samples');value=precision_score(observed,predicted,sample_weight=sample_weight,average='samples')
  case('precision_weighted');value=precision_score(observed,predicted,sample_weight=sample_weight,average='weighted')
  case('recall');value=recall_score(observed,predicted,sample_weight=sample_weight,average='binary')
  case('recall_macro');value=recall_score(observed,predicted,sample_weight=sample_weight,average='macro')
  case('recall_micro');value=recall_score(observed,predicted,sample_weight=sample_weight,average='micro')
  case('recall_samples');value=recall_score(observed,predicted,sample_weight=sample_weight,average='samples')
  case('recall_weighted');value=recall_score(observed,predicted,sample_weight=sample_weight,average='weighted')
  case('adjusted_mutual_info_score','adjusted_rand_score','completeness_score','fowlkes_mallows_score', &
    'homogeneity_score','mutual_info_score','normalized_mutual_info_score','rand_score','v_measure_score')
   call require(.false.,'clustering scorers require rank-one labels even for a single output')
  case default
   call require(size(observed,2)==1.and.size(predicted,2)==1, &
    'matrix scorer is not a bound prediction metric; probability scorers require direct metric calls')
   value=named_label_score(scoring,observed(:,1),predicted(:,1),sample_weight)
  end select
 end function
end module
