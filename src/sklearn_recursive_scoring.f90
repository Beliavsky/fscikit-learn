! RFECV scorer dispatch: sklearn 1.6.1 metrics/_scorer.py and utils/_response.py.
! Original typed storage/callback adapters are MIT; upstream BSD notices retained.
module sklearn_recursive_scoring
  use sklearn_common,only:dp,require,label_index
  use sklearn_sparse,only:csr_matrix
  use sklearn_recursive_bases,only:recursive_regression,recursive_labels,recursive_probabilities,recursive_decisions
  use sklearn_named_metrics,only:is_clustering_scorer,named_clustering_score,known_scorer,is_regression_scorer,named_regression_score,named_label_score
  use sklearn_named_metrics,only:named_regression_matrix_score,named_matrix_label_score
  use sklearn_metrics,only:r2_score,accuracy_score,roc_auc_score,average_precision_score,top_k_accuracy_score,log_loss,brier_score_loss
  use sklearn_matrix_classification,only:classifier_metadata,matrix_classifier_method,classifier_matrix_response,classifier_integer_labels
  use sklearn_classifier_response_scoring,only:classifier_response_score,is_classifier_response_scorer
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_matrix_regression,only:predict_matrix_regressor
  use sklearn_multitask,only:multi_task_elastic_net,multi_task_lasso
  implicit none
  private
  public::recursive_cv_scorer,recursive_cv_score,validate_recursive_scorer
  public::recursive_matrix_cv_scorer,recursive_matrix_cv_score
  public::validate_recursive_matrix_score_weights
  abstract interface
    recursive real(dp)function recursive_matrix_cv_scorer(model,y,x,stored,sample_weight)result(value)
      import dp,csr_matrix
      class(*),intent(in)::model
      real(dp),intent(in)::y(:,:)
      real(dp),optional,intent(in)::x(:,:),sample_weight(:)
      type(csr_matrix),optional,intent(in)::stored
    end function
    recursive real(dp)function recursive_cv_scorer(model,x,stored,yr,yi,sample_weight)result(value)
      import dp,csr_matrix
      class(*),intent(in)::model
      real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
      type(csr_matrix),optional,intent(in)::stored
      integer,optional,intent(in)::yi(:)
    end function
  end interface
contains
  subroutine validate_recursive_matrix_score_weights(model,sample_weight)
    class(*),intent(in)::model
    real(dp),optional,intent(in)::sample_weight(:)
    if(.not.present(sample_weight))return
    ! These exact Source 1.6.1 classes have invalid inherited check_input
    ! metadata requests. Their CV subclasses have different valid requests.
    select type(model)
    type is(multi_task_elastic_net)
      call require(.false.,'Source multi-task scoring metadata has invalid check_input requests')
    type is(multi_task_lasso)
      call require(.false.,'Source multi-task scoring metadata has invalid check_input requests')
    end select
  end subroutine
  recursive real(dp)function recursive_matrix_cv_score(model,name,callback,y,x,stored,sample_weight)result(value)
    class(*),intent(in)::model
    character(*),intent(in)::name
    procedure(recursive_matrix_cv_scorer),pointer,intent(in)::callback
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::prediction(:,:)
    type(matrix_prediction)::response
    integer,allocatable::labels(:,:)
    call validate_recursive_matrix_score_weights(model,sample_weight)
    if(associated(callback))then
      value=callback(model,y,x,stored,sample_weight);return
    endif
    if(matrix_classifier_method(model,'predict'))then
      labels=classifier_integer_labels(y)
      if(is_classifier_response_scorer(name))then
        value=classifier_response_score(model,name,labels,x,stored,sample_weight);return
      endif
      if(present(stored))then
        response=classifier_matrix_response(model,stored,'predict')
      else
        response=classifier_matrix_response(model,x,'predict')
      endif
      if(is_regression_scorer(name))then
        value=named_regression_matrix_score(name,y,response%values,sample_weight)
      else if(name=='auto')then
        value=accuracy_score(labels,int(response%values),sample_weight=sample_weight)
      else
        value=named_matrix_label_score(name,labels,int(response%values),sample_weight)
      endif
      return
    endif
    call require(name=='auto'.or.is_regression_scorer(name),'RFECV matrix regression requires a regression scorer')
    if(present(stored))then
      prediction=predict_matrix_regressor(model,stored)
    else
      prediction=predict_matrix_regressor(model,x)
    endif
    if(name=='auto')then
      value=r2_score(y,prediction,sample_weight=sample_weight)
    else
      value=named_regression_matrix_score(name,y,prediction,sample_weight)
    endif
  end function
  subroutine validate_recursive_scorer(name,callback)
    character(*),intent(in)::name
    procedure(recursive_cv_scorer),pointer,intent(in)::callback
    call require(name=='auto'.or.known_scorer(name).or.associated(callback),'unknown RFECV scorer')
  end subroutine
  recursive real(dp)function recursive_cv_score(model,name,callback,x,stored,yr,yi,sample_weight)result(value)
    class(*),intent(in)::model
    character(*),intent(in)::name
    procedure(recursive_cv_scorer),pointer,intent(in)::callback
    real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::prediction(:),prob(:,:),response(:,:)
    integer,allocatable::predicted(:),classes(:)
    type(matrix_prediction)::metadata
    integer::positive
    character(8)::method,average
    call validate_recursive_scorer(name,callback)
    if(associated(callback))then
      value=callback(model,x,stored,yr,yi,sample_weight);return
    endif
    if(present(yr))then
      prediction=recursive_regression(model,x,stored)
      if(name=='auto')then
        value=r2_score(yr,prediction,sample_weight=sample_weight)
      else if(is_clustering_scorer(name))then
        value=named_clustering_score(name,yr,prediction,sample_weight)
      else
        call require(is_regression_scorer(name),'RFECV regressor requires a regression scorer')
        value=named_regression_score(name,yr,prediction,sample_weight)
      endif
      return
    endif
    if(name=='auto')then
      value=accuracy_score(yi,recursive_labels(model,x,stored),sample_weight=sample_weight);return
    endif
    select case(name)
    case('neg_log_loss','neg_brier_score','roc_auc','average_precision','top_k_accuracy', &
      'roc_auc_ovo','roc_auc_ovo_weighted','roc_auc_ovr','roc_auc_ovr_weighted')
      metadata=classifier_metadata(model)
      call require(allocated(metadata%array_classes),'RFECV scorer requires vector class metadata')
      classes=metadata%array_classes;positive=classes(size(classes))
      if(name=='average_precision'.and.size(classes)<=2)then
        positive=1;call require(any(classes==positive),'average_precision requires fitted positive label 1')
      endif
      if(name=='roc_auc'.or.name=='average_precision'.or.name=='top_k_accuracy')then
        if(name=='roc_auc')call require(size(classes)<=2,'roc_auc requires binary fitted classes')
        if(matrix_classifier_method(model,'decision_function'))then
          response=recursive_decisions(model,x,stored)
          if(size(classes)==2.and.positive==classes(1))response=-response
        else
          call require(matrix_classifier_method(model,'predict_proba'),'RFECV scorer requires predict_proba')
          prob=recursive_probabilities(model,x,stored)
          if(size(classes)<=2)then
            call require(size(prob,2)>=2,'binary response requires two probability columns')
            response=prob(:,label_index(classes,positive):label_index(classes,positive))
          else
            response=prob
          endif
        endif
        if(name=='roc_auc')then
          value=roc_auc_score(yi,response(:,1),sample_weight=sample_weight)
        else if(name=='top_k_accuracy')then
          if(size(classes)<=2)then
            value=top_k_accuracy_score(yi,response(:,1),sample_weight=sample_weight)
          else
            value=top_k_accuracy_score(yi,response,sample_weight=sample_weight)
          endif
        else if(size(classes)<=2)then
          value=average_precision_score(yi,response(:,1),pos_label=positive,sample_weight=sample_weight)
        else
          value=average_precision_score(yi,response,sample_weight=sample_weight)
        endif
      else
        call require(matrix_classifier_method(model,'predict_proba'),'RFECV scorer requires predict_proba')
        prob=recursive_probabilities(model,x,stored)
        if(size(classes)<=2)call require(size(prob,2)>=2,'binary response requires two probability columns')
        if(index(name,'roc_auc_')==1)then
          method='ovr';if(index(name,'ovo')>0)method='ovo'
          average='macro';if(index(name,'weighted')>0)average='weighted'
          if(size(classes)<=2)then
            value=roc_auc_score(yi,prob(:,size(classes)),sample_weight=sample_weight)
          else
            value=roc_auc_score(yi,prob,average=trim(average),multi_class=trim(method),sample_weight=sample_weight)
          endif
        else if(name=='neg_brier_score')then
          call require(size(classes)<=2,'neg_brier_score requires binary classification')
          value=-brier_score_loss(yi,prob(:,size(classes)),pos_label=positive,sample_weight=sample_weight)
        else if(size(classes)<=2)then
          value=-log_loss(yi,prob(:,size(classes)),sample_weight=sample_weight)
        else
          value=-log_loss(yi,prob,sample_weight=sample_weight)
        endif
      endif
    case default
      predicted=recursive_labels(model,x,stored)
      if(is_regression_scorer(name))then
        value=named_regression_score(name,real(yi,dp),real(predicted,dp),sample_weight)
      else
        value=named_label_score(name,yi,predicted,sample_weight)
      endif
    end select
  end function
end module
