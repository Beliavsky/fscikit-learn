! sklearn 1.6.1 _scorer.py/_response.py processing for native classifier leaves.
! Typed dense/CSR response adapters are MIT; upstream BSD notices are retained.
module sklearn_classifier_response_scoring
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_matrix_classification,only:classifier_metadata,classifier_matrix_response,matrix_classifier_method
  use sklearn_response_storage,only:matrix_prediction,list_metadata,vector_metadata
  use sklearn_metrics,only:roc_auc_score,average_precision_score,log_loss,brier_score_loss,top_k_accuracy_score
  implicit none
  private
  public::classifier_response_score,is_classifier_response_scorer,classifier_response_values_score
contains
  logical function is_classifier_response_scorer(name)result(value)
    character(*),intent(in)::name
    value=any(name==[character(24)::'roc_auc','average_precision','neg_log_loss','neg_brier_score','top_k_accuracy', &
      'roc_auc_ovo','roc_auc_ovo_weighted','roc_auc_ovr','roc_auc_ovr_weighted'])
  end function
  real(dp)function classifier_response_score(model,name,y,x,stored,sample_weight)result(value)
    class(*),intent(in)::model
    character(*),intent(in)::name
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    type(matrix_prediction)::metadata,prediction
    logical::decision
    character(20)::method
    call require(is_classifier_response_scorer(name),'unknown classifier response scorer')
    metadata=classifier_metadata(model)
    decision=(name=='roc_auc'.or.name=='average_precision'.or.name=='top_k_accuracy').and. &
      matrix_classifier_method(model,'decision_function')
    method='predict_proba';if(decision)method='decision_function'
    if(present(stored))then
      prediction=classifier_matrix_response(model,stored,trim(method))
    else
      prediction=classifier_matrix_response(model,x,trim(method))
    endif
    value=classifier_response_values_score(name,y,metadata,prediction,decision,sample_weight)
  end function
  real(dp)function classifier_response_values_score(name,y,metadata,prediction,decision,sample_weight)result(value)
    character(*),intent(in)::name
    integer,intent(in)::y(:,:)
    type(matrix_prediction),intent(in)::metadata,prediction
    logical,intent(in)::decision
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::response(:,:)
    integer::kind,first,last,column,i
    logical::vector
    character(8)::average,multi_class
    if(allocated(metadata%classes))then
      call list_metadata(metadata%classes,kind,first,last,column)
    else
      call vector_metadata(metadata%array_classes,name,kind,first,last,column)
    endif
    vector=.false.
    if(allocated(prediction%outputs))then
      call require(kind==3,'Source probability list is not compressed for this class metadata')
      allocate(response(size(prediction%outputs(1)%values,1),size(prediction%outputs)))
      do i=1,size(prediction%outputs)
        response(:,i)=prediction%outputs(i)%values(:,size(prediction%outputs(i)%values,2))
      enddo
    else
      response=prediction%values
    endif
    if(kind==1)then
      if(decision)then
        if(last==first)response=-response
      else
        call require(size(response,2)>=2,'binary probability response needs two columns')
        call require(column>0.and.column<=size(response,2),'binary probability class column is absent')
        response=response(:,column:column);vector=.true.
      endif
    endif
    select case(name)
    case('neg_log_loss')
      if(vector)then
        value=-log_loss(y,response(:,1),sample_weight=sample_weight)
      else
        value=-log_loss(y,response,sample_weight=sample_weight)
      endif
    case('neg_brier_score')
      call require(size(y,2)==1.and.size(response,2)==1,'Brier score requires binary vector targets and responses')
      value=-brier_score_loss(y(:,1),response(:,1),sample_weight=sample_weight)
    case('top_k_accuracy')
      call require(size(y,2)==1,'top-k does not support multilabel targets')
      if(vector)then
        value=top_k_accuracy_score(y(:,1),response(:,1),sample_weight=sample_weight)
      else
        value=top_k_accuracy_score(y(:,1),response,sample_weight=sample_weight)
      endif
    case('average_precision')
      if(vector)call require(size(y,2)==1,'multilabel average precision requires a matrix response')
      value=average_precision_score(y,response,sample_weight=sample_weight)
    case default
      if(vector)call require(size(y,2)==1,'multilabel ROC AUC requires a matrix response')
      average='macro';if(index(name,'weighted')>0)average='weighted'
      multi_class='raise'
      if(index(name,'ovo')>0)multi_class='ovo'
      if(index(name,'ovr')>0)multi_class='ovr'
      value=roc_auc_score(y,response,average=trim(average),sample_weight=sample_weight,multi_class=trim(multi_class))
    end select
  end function
end module
