! Named predict scorers from sklearn 1.6.1 metrics/_scorer.py (BSD-3-Clause).
! Typed dispatch is MIT integration; retained scikit-learn license in LICENSES/.
module sklearn_named_metrics
 use sklearn_common,only:dp,require
 use sklearn_metrics
 implicit none
 private
 public::named_regression_score,named_label_score,is_regression_scorer,get_scorer_names,known_scorer
 public::named_regression_matrix_score,named_matrix_label_score
 public::is_clustering_scorer,named_clustering_score
 character(64),parameter::names(56)=[character(64):: &
  'accuracy', &
  'adjusted_mutual_info_score', &
  'adjusted_rand_score', &
  'average_precision', &
  'balanced_accuracy', &
  'completeness_score', &
  'd2_absolute_error_score', &
  'explained_variance', &
  'f1', &
  'f1_macro', &
  'f1_micro', &
  'f1_samples', &
  'f1_weighted', &
  'fowlkes_mallows_score', &
  'homogeneity_score', &
  'jaccard', &
  'jaccard_macro', &
  'jaccard_micro', &
  'jaccard_samples', &
  'jaccard_weighted', &
  'matthews_corrcoef', &
  'mutual_info_score', &
  'neg_brier_score', &
  'neg_log_loss', &
  'neg_max_error', &
  'neg_mean_absolute_error', &
  'neg_mean_absolute_percentage_error', &
  'neg_mean_gamma_deviance', &
  'neg_mean_poisson_deviance', &
  'neg_mean_squared_error', &
  'neg_mean_squared_log_error', &
  'neg_median_absolute_error', &
  'neg_negative_likelihood_ratio', &
  'neg_root_mean_squared_error', &
  'neg_root_mean_squared_log_error', &
  'normalized_mutual_info_score', &
  'positive_likelihood_ratio', &
  'precision', &
  'precision_macro', &
  'precision_micro', &
  'precision_samples', &
  'precision_weighted', &
  'r2', &
  'rand_score', &
  'recall', &
  'recall_macro', &
  'recall_micro', &
  'recall_samples', &
  'recall_weighted', &
  'roc_auc', &
  'roc_auc_ovo', &
  'roc_auc_ovo_weighted', &
  'roc_auc_ovr', &
  'roc_auc_ovr_weighted', &
  'top_k_accuracy', &
  'v_measure_score']
contains
 function get_scorer_names() result(value)
  character(64),allocatable::value(:)
  value=names
 end function
 logical function known_scorer(name)
  character(*),intent(in)::name
  known_scorer=any(names==name)
 end function
 logical function is_regression_scorer(name)
  character(*),intent(in)::name
  select case(name)
  case('d2_absolute_error_score');is_regression_scorer=.true.
  case('explained_variance');is_regression_scorer=.true.
  case('neg_max_error');is_regression_scorer=.true.
  case('neg_mean_absolute_error');is_regression_scorer=.true.
  case('neg_mean_absolute_percentage_error');is_regression_scorer=.true.
  case('neg_mean_gamma_deviance');is_regression_scorer=.true.
  case('neg_mean_poisson_deviance');is_regression_scorer=.true.
  case('neg_mean_squared_error');is_regression_scorer=.true.
  case('neg_mean_squared_log_error');is_regression_scorer=.true.
  case('neg_median_absolute_error');is_regression_scorer=.true.
  case('neg_root_mean_squared_error');is_regression_scorer=.true.
  case('neg_root_mean_squared_log_error');is_regression_scorer=.true.
  case('r2');is_regression_scorer=.true.
  case default;is_regression_scorer=.false.
  end select
 end function
 logical function is_clustering_scorer(name)result(value)
  character(*),intent(in)::name
  value=any(name==[character(64)::'adjusted_mutual_info_score','adjusted_rand_score', &
   'completeness_score','fowlkes_mallows_score','homogeneity_score','mutual_info_score', &
   'normalized_mutual_info_score','rand_score','v_measure_score'])
 end function
 real(dp)function named_clustering_score(name,y,p,sample_weight)result(value)
  character(*),intent(in)::name
  class(*),intent(in)::y(..),p(..)
  real(dp),optional,intent(in)::sample_weight(:)
  call require(is_clustering_scorer(name),'unknown named clustering scorer')
  call require(.not.present(sample_weight),'clustering scorer does not accept sample_weight')
  select case(name)
  case('adjusted_mutual_info_score');value=adjusted_mutual_info_score(y,p)
  case('adjusted_rand_score');value=adjusted_rand_score(y,p)
  case('completeness_score');value=completeness_score(y,p)
  case('fowlkes_mallows_score');value=fowlkes_mallows_score(y,p)
  case('homogeneity_score');value=homogeneity_score(y,p)
  case('mutual_info_score');value=mutual_info_score(y,p)
  case('normalized_mutual_info_score');value=normalized_mutual_info_score(y,p)
  case('rand_score');value=rand_score(y,p)
  case('v_measure_score');value=v_measure_score(y,p)
  end select
 end function
 real(dp) function named_regression_score(name,y,p,sample_weight) result(value)
  character(*),intent(in)::name
  real(dp),intent(in)::y(:),p(:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=0
  select case(name)
  case('d2_absolute_error_score');value=d2_absolute_error_score(y,p,sample_weight=sample_weight)
  case('explained_variance');value=explained_variance_score(y,p,sample_weight=sample_weight)
  case('neg_max_error')
   call require(.not.present(sample_weight),'max_error does not accept sample_weight')
   value=-max_error(y,p)
  case('neg_mean_absolute_error');value=-mean_absolute_error(y,p,sample_weight=sample_weight)
  case('neg_mean_absolute_percentage_error');value=-mean_absolute_percentage_error(y,p,sample_weight=sample_weight)
  case('neg_mean_gamma_deviance');value=-mean_gamma_deviance(y,p,sample_weight=sample_weight)
  case('neg_mean_poisson_deviance');value=-mean_poisson_deviance(y,p,sample_weight=sample_weight)
  case('neg_mean_squared_error');value=-mean_squared_error(y,p,sample_weight=sample_weight)
  case('neg_mean_squared_log_error');value=-mean_squared_log_error(y,p,sample_weight=sample_weight)
  case('neg_median_absolute_error');value=-median_absolute_error(y,p,sample_weight=sample_weight)
  case('neg_root_mean_squared_error');value=-root_mean_squared_error(y,p,sample_weight=sample_weight)
  case('neg_root_mean_squared_log_error');value=-root_mean_squared_log_error(y,p,sample_weight=sample_weight)
  case('r2');value=r2_score(y,p,sample_weight=sample_weight)
  case default;call require(.false.,'unsupported named regression scorer')
  end select
 end function
 real(dp) function named_regression_matrix_score(name,y,p,sample_weight) result(value)
  character(*),intent(in)::name
  real(dp),intent(in)::y(:,:),p(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=0
  if(size(y,2)>1)call require(.not.any(name==[character(32)::'neg_max_error','neg_mean_gamma_deviance', &
   'neg_mean_poisson_deviance']),'regression scorer does not support multioutput targets')
  select case(name)
  case('d2_absolute_error_score');value=d2_absolute_error_score(y,p,sample_weight=sample_weight)
  case('explained_variance');value=explained_variance_score(y,p,sample_weight=sample_weight)
  case('neg_max_error')
   call require(.not.present(sample_weight),'max_error does not accept sample_weight')
   value=-max_error(y,p)
  case('neg_mean_absolute_error');value=-mean_absolute_error(y,p,sample_weight=sample_weight)
  case('neg_mean_absolute_percentage_error');value=-mean_absolute_percentage_error(y,p,sample_weight=sample_weight)
  case('neg_mean_gamma_deviance');value=-mean_gamma_deviance(y,p,sample_weight=sample_weight)
  case('neg_mean_poisson_deviance');value=-mean_poisson_deviance(y,p,sample_weight=sample_weight)
  case('neg_mean_squared_error');value=-mean_squared_error(y,p,sample_weight=sample_weight)
  case('neg_mean_squared_log_error');value=-mean_squared_log_error(y,p,sample_weight=sample_weight)
  case('neg_median_absolute_error');value=-median_absolute_error(y,p,sample_weight=sample_weight)
  case('neg_root_mean_squared_error');value=-root_mean_squared_error(y,p,sample_weight=sample_weight)
  case('neg_root_mean_squared_log_error');value=-root_mean_squared_log_error(y,p,sample_weight=sample_weight)
  case('r2');value=r2_score(y,p,sample_weight=sample_weight)
  case default;call require(.false.,'unsupported named regression scorer')
  end select
 end function
 real(dp) function named_label_score(name,y,p,sample_weight) result(value)
  character(*),intent(in)::name
  integer,intent(in)::y(:),p(:)
  real(dp),optional,intent(in)::sample_weight(:)
  real(dp)::ratios(2)
  value=0
  select case(name)
  case('accuracy');value=accuracy_score(y,p,sample_weight=sample_weight)
  case('balanced_accuracy');value=balanced_accuracy_score(y,p,sample_weight=sample_weight)
  case('f1');value=f1_score(y,p,sample_weight=sample_weight,average='binary')
  case('f1_macro');value=f1_score(y,p,sample_weight=sample_weight,average='macro')
  case('f1_micro');value=f1_score(y,p,sample_weight=sample_weight,average='micro')
  case('f1_samples');value=f1_score(y,p,sample_weight=sample_weight,average='samples')
  case('f1_weighted');value=f1_score(y,p,sample_weight=sample_weight,average='weighted')
  case('jaccard');value=jaccard_score(y,p,sample_weight=sample_weight,average='binary')
  case('jaccard_macro');value=jaccard_score(y,p,sample_weight=sample_weight,average='macro')
  case('jaccard_micro');value=jaccard_score(y,p,sample_weight=sample_weight,average='micro')
  case('jaccard_samples');value=jaccard_score(y,p,sample_weight=sample_weight,average='samples')
  case('jaccard_weighted');value=jaccard_score(y,p,sample_weight=sample_weight,average='weighted')
  case('matthews_corrcoef');value=matthews_corrcoef(y,p,sample_weight=sample_weight)
  case('neg_negative_likelihood_ratio')
   call require(.not.present(sample_weight),'likelihood ratio scorer does not accept sample_weight')
   ratios=class_likelihood_ratios(y,p,sample_weight=sample_weight)
   value=-ratios(2)
  case('positive_likelihood_ratio')
   call require(.not.present(sample_weight),'likelihood ratio scorer does not accept sample_weight')
   ratios=class_likelihood_ratios(y,p,sample_weight=sample_weight)
   value=ratios(1)
  case('precision');value=precision_score(y,p,sample_weight=sample_weight,average='binary')
  case('precision_macro');value=precision_score(y,p,sample_weight=sample_weight,average='macro')
  case('precision_micro');value=precision_score(y,p,sample_weight=sample_weight,average='micro')
  case('precision_samples');value=precision_score(y,p,sample_weight=sample_weight,average='samples')
  case('precision_weighted');value=precision_score(y,p,sample_weight=sample_weight,average='weighted')
  case('recall');value=recall_score(y,p,sample_weight=sample_weight,average='binary')
  case('recall_macro');value=recall_score(y,p,sample_weight=sample_weight,average='macro')
  case('recall_micro');value=recall_score(y,p,sample_weight=sample_weight,average='micro')
  case('recall_samples');value=recall_score(y,p,sample_weight=sample_weight,average='samples')
  case('recall_weighted');value=recall_score(y,p,sample_weight=sample_weight,average='weighted')
  case( &
   'adjusted_mutual_info_score', &
   'adjusted_rand_score', &
   'completeness_score', &
   'fowlkes_mallows_score', &
   'homogeneity_score', &
   'mutual_info_score', &
   'normalized_mutual_info_score', &
   'rand_score', &
   'v_measure_score')
   value=named_clustering_score(name,y,p,sample_weight)
  case default;call require(.false.,'unsupported named label scorer')
  end select
 end function
 real(dp)function named_matrix_label_score(name,y,p,sample_weight)result(value)
  character(*),intent(in)::name
  integer,intent(in)::y(:,:),p(:,:)
  real(dp),optional,intent(in)::sample_weight(:)
  value=0
  select case(name)
  case('accuracy');value=accuracy_score(y,p,sample_weight=sample_weight)
  case('balanced_accuracy');value=balanced_accuracy_score(y,p,sample_weight=sample_weight)
  case('f1');value=f1_score(y,p,sample_weight=sample_weight,average='binary')
  case('f1_macro');value=f1_score(y,p,sample_weight=sample_weight,average='macro')
  case('f1_micro');value=f1_score(y,p,sample_weight=sample_weight,average='micro')
  case('f1_samples');value=f1_score(y,p,sample_weight=sample_weight,average='samples')
  case('f1_weighted');value=f1_score(y,p,sample_weight=sample_weight,average='weighted')
  case('jaccard');value=jaccard_score(y,p,sample_weight=sample_weight,average='binary')
  case('jaccard_macro');value=jaccard_score(y,p,sample_weight=sample_weight,average='macro')
  case('jaccard_micro');value=jaccard_score(y,p,sample_weight=sample_weight,average='micro')
  case('jaccard_samples');value=jaccard_score(y,p,sample_weight=sample_weight,average='samples')
  case('jaccard_weighted');value=jaccard_score(y,p,sample_weight=sample_weight,average='weighted')
  case('matthews_corrcoef');value=matthews_corrcoef(y,p,sample_weight=sample_weight)
  case('precision');value=precision_score(y,p,sample_weight=sample_weight,average='binary')
  case('precision_macro');value=precision_score(y,p,sample_weight=sample_weight,average='macro')
  case('precision_micro');value=precision_score(y,p,sample_weight=sample_weight,average='micro')
  case('precision_samples');value=precision_score(y,p,sample_weight=sample_weight,average='samples')
  case('precision_weighted');value=precision_score(y,p,sample_weight=sample_weight,average='weighted')
  case('recall');value=recall_score(y,p,sample_weight=sample_weight,average='binary')
  case('recall_macro');value=recall_score(y,p,sample_weight=sample_weight,average='macro')
  case('recall_micro');value=recall_score(y,p,sample_weight=sample_weight,average='micro')
  case('recall_samples');value=recall_score(y,p,sample_weight=sample_weight,average='samples')
  case('recall_weighted');value=recall_score(y,p,sample_weight=sample_weight,average='weighted')
  case('adjusted_mutual_info_score','adjusted_rand_score','completeness_score','fowlkes_mallows_score', &
    'homogeneity_score','mutual_info_score','normalized_mutual_info_score','rand_score','v_measure_score')
   call require(.false.,'clustering scorers require rank-one labels even for a single output')
  case default
   call require(size(y,2)==1.and.size(p,2)==1, &
    'matrix scorer is not a bound prediction metric; probability scorers require direct metric calls')
   value=named_label_score(name,y(:,1),p(:,1),sample_weight)
  end select
 end function
end module
