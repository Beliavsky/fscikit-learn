! Classifier scorer response/domain rules: sklearn 1.6.1 metrics/_scorer.py
! and utils/_response.py (BSD-3-Clause). Typed dispatch is original MIT.
module sklearn_classifier_scorers
  use sklearn_common,only:dp,unique_labels
  use sklearn_named_metrics,only:known_scorer,is_regression_scorer,named_regression_score,named_label_score
  use sklearn_metrics
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan
  implicit none
  private
  public::classifier_named_score,classifier_uses_decisions
contains
  logical function classifier_uses_decisions(name)result(value)
    character(*),intent(in)::name
    value=name=='roc_auc'.or.name=='average_precision'.or.name=='top_k_accuracy'
  end function
  logical function unweighted_only(name)result(value)
    character(*),intent(in)::name
    select case(name)
    case('adjusted_mutual_info_score','adjusted_rand_score','completeness_score','fowlkes_mallows_score', &
      'homogeneity_score','mutual_info_score','normalized_mutual_info_score','rand_score','v_measure_score', &
      'positive_likelihood_ratio','neg_negative_likelihood_ratio','neg_max_error')
      value=.true.
    case default;value=.false.
    end select
  end function
  logical function needs_positive_label(name)result(value)
    character(*),intent(in)::name
    value=name=='f1'.or.name=='precision'.or.name=='recall'.or.name=='jaccard'.or.name=='average_precision'
  end function
  real(dp)function regression_matrix_score(name,y,p,w)result(value)
    character(*),intent(in)::name
    real(dp),intent(in)::y(:,:),p(:,:)
    real(dp),optional,intent(in)::w(:)
    select case(name)
    case('d2_absolute_error_score');value=d2_absolute_error_score(y,p,sample_weight=w)
    case('explained_variance');value=explained_variance_score(y,p,sample_weight=w)
    case('neg_mean_absolute_error');value=-mean_absolute_error(y,p,sample_weight=w)
    case('neg_mean_absolute_percentage_error');value=-mean_absolute_percentage_error(y,p,sample_weight=w)
    case('neg_mean_squared_error');value=-mean_squared_error(y,p,sample_weight=w)
    case('neg_mean_squared_log_error');value=-mean_squared_log_error(y,p,sample_weight=w)
    case('neg_median_absolute_error');value=-median_absolute_error(y,p,sample_weight=w)
    case('neg_root_mean_squared_error');value=-root_mean_squared_error(y,p,sample_weight=w)
    case('neg_root_mean_squared_log_error');value=-root_mean_squared_log_error(y,p,sample_weight=w)
    case('r2');value=r2_score(y,p,sample_weight=w)
    case default;value=ieee_value(0._dp,ieee_quiet_nan)
    end select
  end function
  real(dp)function classifier_named_score(name,y,p,decisions,classes,valid,sample_weight,identity)result(value)
    character(*),intent(in)::name
    integer,intent(in)::y(:,:),p(:,:),classes(:)
    real(dp),intent(in)::decisions(:,:)
    logical,intent(out)::valid
    real(dp),optional,intent(in)::sample_weight(:)
    logical,optional,intent(in)::identity
    integer,allocatable::labels(:),indicator(:,:)
    real(dp),allocatable::margin(:)
    logical::multi,is_identity
    character(:),allocatable::average
    integer::at
    value=ieee_value(0._dp,ieee_quiet_nan);valid=.false.
    if(.not.known_scorer(name))return
    is_identity=.false.;if(present(identity))is_identity=identity
    multi=size(y,2)>1
    if(is_identity.and.multi)return
    if(present(sample_weight))then
      if(unweighted_only(name))return
    endif
    ! These registered scorers require predict_proba, which neither the real
    ! RidgeClassifier nor source's LOO identity classifier provides.
    select case(name)
    case('neg_brier_score','neg_log_loss','roc_auc_ovo','roc_auc_ovo_weighted','roc_auc_ovr','roc_auc_ovr_weighted')
      return
    end select
    if(needs_positive_label(name))then
      if(.not.any(classes==1))return
    endif
    if(is_regression_scorer(name))then
      select case(name)
      case('neg_mean_squared_log_error','neg_root_mean_squared_log_error')
        if(any(y<0).or.any(p<0))return
      case('neg_mean_gamma_deviance')
        if(multi.or.any(y<=0).or.any(p<=0))return
      case('neg_mean_poisson_deviance')
        if(multi.or.any(y<0).or.any(p<=0))return
      case('neg_max_error')
        if(multi)return
      end select
      valid=.true.
      if(multi)then
        value=regression_matrix_score(name,real(y,dp),real(p,dp),sample_weight)
      else
        value=named_regression_score(name,real(y(:,1),dp),real(p(:,1),dp),sample_weight)
      endif
      return
    endif
    if(name=='roc_auc'.or.name=='average_precision'.or.name=='top_k_accuracy')then
      if(.not.all(ieee_is_finite(decisions)))return
      if(multi)then
        if(name=='top_k_accuracy')return
        if(name=='roc_auc')then
          if(any(y< -1).or.any(y>1))return
          indicator=merge(1,0,y==1)
          value=roc_auc_score(indicator,decisions,sample_weight=sample_weight)
        else
          indicator=merge(1,0,y==1)
          value=average_precision_score(indicator,decisions,sample_weight=sample_weight)
        endif
      else
        labels=unique_labels(y(:,1))
        if(name=='roc_auc'.and.size(labels)==1)then
          if(size(decisions,2)>2)return
          valid=.true.;return
        endif
        if(size(decisions,2)==1)then
          margin=decisions(:,1)
          if(size(classes)==1)margin=-margin
          select case(name)
          case('roc_auc')
            if(size(labels)>2)return
            value=roc_auc_score(y(:,1),margin,sample_weight=sample_weight)
          case('average_precision')
            if(size(labels)>2)return
            value=average_precision_score(y(:,1),margin,pos_label=1,sample_weight=sample_weight)
          case('top_k_accuracy')
            if(size(labels)/=2)return
            value=top_k_accuracy_score(y(:,1),margin,sample_weight=sample_weight)
          end select
        else
          if(name=='roc_auc')return
          if(size(labels)<3.or.size(labels)/=size(decisions,2))return
          if(name=='average_precision')then
            value=average_precision_score(y(:,1),decisions,sample_weight=sample_weight)
          else
            value=top_k_accuracy_score(y(:,1),decisions,sample_weight=sample_weight)
          endif
        endif
      endif
      valid=.true.;return
    endif
    if(.not.multi)then
      labels=unique_labels([y(:,1),p(:,1)])
      if(needs_positive_label(name))then
        if(size(labels)>2)return
        if(size(labels)==2.and..not.any(labels==1))return
      endif
      if(index(name,'_samples')>0)return
      if(name=='positive_likelihood_ratio'.or.name=='neg_negative_likelihood_ratio')then
        if(size(labels)>2)return
      endif
      value=named_label_score(name,y(:,1),p(:,1),sample_weight)
    else
      if(name=='accuracy')then
        value=accuracy_score(y,p,sample_weight=sample_weight)
      else
        at=index(name,'_');if(at==0)return
        if(any(y/=0))then
          labels=unique_labels(pack(reshape(y,[size(y)]),reshape(y/=0,[size(y)])))
          if(size(labels)>1)return
        endif
        average=trim(name(at+1:))
        if(average/='macro'.and.average/='micro'.and.average/='weighted'.and.average/='samples')return
        select case(name(:at-1))
        case('f1');value=f1_score(y,p,average=average,sample_weight=sample_weight)
        case('precision');value=precision_score(y,p,average=average,sample_weight=sample_weight)
        case('recall');value=recall_score(y,p,average=average,sample_weight=sample_weight)
        case('jaccard');value=jaccard_score(y,p,average=average,sample_weight=sample_weight)
        case default;return
        end select
      endif
    endif
    valid=.true.
  end function
end module
