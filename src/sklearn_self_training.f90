! Self-training loop adapted from sklearn 1.6.1 semi_supervised/_self_training.py.
! See THIRD_PARTY_NOTICES.md and LICENSES/scikit-learn-COPYING (BSD-3-Clause).
module sklearn_self_training
  use sklearn_common, only: dp,require
  use sklearn_metrics, only: accuracy_score
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use sklearn_libsvm_sparse,only:sparse_rows
  use sklearn_sparse_leaf_dispatch,only:sparse_leaf_supported,sparse_train_classifier,sparse_labels,sparse_probabilities,sparse_decisions
  use sklearn_ridge_classification,only:ridge_classifier
  use sklearn_linear_model, only: logistic_regression
  use sklearn_naive_bayes, only: gaussian_nb,multinomial_nb,categorical_nb
  use sklearn_base_dispatch, only: train_classifier,base_classes,predict_labels=>labels, &
    probabilities,base_supported,base_decision,decisions,supports_probability=>base_proba
  use sklearn_sgd_clone, only: reset_sgd_fit
  use sklearn_mlp_adapters, only: reset_mlp_fit
  use sklearn_classic_gradient_boosting, only: reset_boosting_fit,gradient_boosting_classifier
  use sklearn_hist_gradient_boosting, only: hist_gradient_boosting_classifier
  use sklearn_neural_network, only: mlp_classifier
  use sklearn_sgd, only: sgd_classifier
  use sklearn_adaboost, only: adaboost_classifier
  use sklearn_ieee_math, only: ieee_argmax
  use sklearn_neighbors, only: kneighbors_classifier
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_value,ieee_negative_inf,ieee_is_nan
  implicit none
  private
  public :: self_training_classifier
  type :: self_training_classifier
    real(dp) :: threshold=.75_dp
    character(16) :: criterion='threshold'
    integer :: k_best=10,max_iter=10,n_iter_=0,n_features_in_=0
    character(16) :: termination_condition_=''
    integer, allocatable :: classes_(:),transduction_(:),labeled_iter_(:)
    class(*), allocatable :: estimator_
    logical, private :: fitted_=.false.
  contains
    procedure,private::fit_dense=>self_fit,fit_csr=>self_fit_csr,fit_csc=>self_fit_csc
    generic::fit=>fit_dense,fit_csr,fit_csc
    procedure,private::proba_dense=>self_proba,proba_csr=>self_proba_csr,proba_csc=>self_proba_csc
    generic::predict_proba=>proba_dense,proba_csr,proba_csc
    procedure,private::log_dense=>self_log_proba,log_csr=>self_log_proba_csr,log_csc=>self_log_proba_csc
    generic::predict_log_proba=>log_dense,log_csr,log_csc
    procedure,private::predict_dense=>self_predict,predict_csr=>self_predict_csr,predict_csc=>self_predict_csc
    generic::predict=>predict_dense,predict_csr,predict_csc
    procedure,private::decision_dense=>self_decision,decision_csr=>self_decision_csr,decision_csc=>self_decision_csc
    generic::decision_function=>decision_dense,decision_csr,decision_csc
    procedure,private::score_dense=>self_score,score_csr=>self_score_csr,score_csc=>self_score_csc
    generic::score=>score_dense,score_csr,score_csc
  end type
contains
  subroutine base_fit(model,x,y)
    class(*), intent(inout) :: model
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    ! Clone only at the wrapper fit boundary. Repeated fits on this same
    ! object intentionally retain warm-start state, as SelfTrainingClassifier.
    call train_classifier(model,x,y)
  end subroutine

  function base_proba(model,x) result(prob)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prob(:,:)
    call require(supports_probability(model),'self-training estimator has no predict_proba')
    prob=probabilities(model,x)
  end function

  logical function confidence_precedes(left,right) result(precedes)
    real(dp),intent(in)::left,right
    ! NumPy partitions NaNs after finite values in -confidence order.
    if(ieee_is_nan(left))then
      precedes=ieee_is_nan(right)
    else if(ieee_is_nan(right))then
      precedes=.true.
    else
      precedes=left>=right
    end if
  end function

  ! Stable merge ordering: equal confidence selects earlier input rows first.
  ! sklearn leaves argpartition's tied-cutoff choice unspecified.
  function confidence_order(values) result(order)
    real(dp), intent(in) :: values(:)
    integer :: order(size(values)),work(size(values)),width,left,middle,right,i,j,k,n
    n=size(values); order=[(i,i=1,n)]; width=1
    do while(width<n)
      left=1
      do while(left<=n-width)
        middle=left+width; right=min(n,left+2*width-1); i=left; j=middle
        do k=left,right
          if(i>=middle) then
            work(k)=order(j); j=j+1
          else if(j>right) then
            work(k)=order(i); i=i+1
          else if(confidence_precedes(values(order(i)),values(order(j)))) then
            work(k)=order(i); i=i+1
          else
            work(k)=order(j); j=j+1
          end if
        end do
        order(left:right)=work(left:right); left=right+1
      end do
      if(width>n/2) exit
      width=2*width
    end do
  end function

  subroutine self_fit(self,x,y,estimator)
    class(self_training_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    class(*),intent(in)::estimator
    call self_fit_core(self,y,estimator,x=x)
  end subroutine
  subroutine self_fit_csr(self,x,y,estimator)
    class(self_training_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),intent(in)::estimator
    call self_fit_core(self,y,estimator,stored=x)
  end subroutine
  subroutine self_fit_csc(self,x,y,estimator)
    class(self_training_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),intent(in)::estimator
    call self_fit_csr(self,csr_from_csc(x),y,estimator)
  end subroutine
  subroutine self_fit_core(self,y,estimator,x,stored)
    class(self_training_classifier), intent(inout) :: self
    real(dp), optional,intent(in) :: x(:,:)
    type(csr_matrix),optional,intent(in)::stored
    integer, intent(in) :: y(:)
    class(*), intent(in) :: estimator
    logical :: labeled(size(y)),selected(size(y))
    integer :: ids(size(y)),i,n,take,column,features
    integer, allocatable :: train(:),query(:),labels(:),prediction(:),order(:)
    real(dp), allocatable :: prob(:,:),confidence(:)
    self%fitted_=.false.
    n=size(y)
    if(present(stored))then
      call stored%validate();features=stored%n_cols
      call require(n>0.and.features>0,'X must be nonempty')
      call require(stored%n_rows==n,'X and y sample counts differ')
      call require(sparse_self_supported(estimator),'self-training estimator has no native sparse fit')
    else
      call require(present(x),'self-training input is missing')
      features=size(x,2)
      call require(n>0.and.features>0,'X must be nonempty')
      call require(size(x,1)==n,'X and y sample counts differ')
    endif
    call require(ieee_is_finite(self%threshold),'self-training threshold must be finite')
    call require(self%threshold>=0.and.self%threshold<1,'self-training threshold must lie in [0,1)')
    call require(self%criterion=='threshold'.or.self%criterion=='k_best','unknown self-training criterion')
    call require(self%k_best>0,'self-training k_best must be positive')
    call require(self%max_iter>=-1,'self-training max_iter must be nonnegative or -1 for unlimited')
    call require(any(y/=-1),'self-training requires labeled samples')
    call require(base_supported(estimator,.true.),'unsupported self-training estimator')
    if(allocated(self%estimator_)) deallocate(self%estimator_)
    allocate(self%estimator_,source=estimator)
    call reset_sgd_fit(self%estimator_)
    call reset_mlp_fit(self%estimator_)
    call reset_boosting_fit(self%estimator_)
    self%n_features_in_=features; self%transduction_=y
    self%labeled_iter_=merge(0,-1,y/=-1); labeled=y/=-1; ids=[(i,i=1,n)]
    self%n_iter_=0; self%termination_condition_=''
    do while(.not.all(labeled))
      if(self%max_iter/=-1.and.self%n_iter_>=self%max_iter) exit
      self%n_iter_=self%n_iter_+1; train=pack(ids,labeled); query=pack(ids,.not.labeled)
      if(present(stored))then
        call fit_sparse_base(self%estimator_,sparse_rows(stored,train),self%transduction_(train))
        prob=probability_sparse_base(self%estimator_,sparse_rows(stored,query))
      else
        call base_fit(self%estimator_,x(train,:),self%transduction_(train))
        prob=base_proba(self%estimator_,x(query,:))
      endif
      labels=base_classes(self%estimator_)
      allocate(confidence(size(query)),prediction(size(query)))
      do i=1,size(query)
        column=ieee_argmax(prob(i,:))
        call require(column<=size(labels),'self-training probability column has no class label')
        confidence(i)=prob(i,column);prediction(i)=labels(column)
      end do
      selected=.false.
      if(self%criterion=='threshold') then
        do i=1,size(query)
          if(ieee_is_nan(confidence(i)))cycle
          selected(query(i))=confidence(i)>self%threshold
        end do
      else
        take=min(self%k_best,size(query)); order=confidence_order(confidence)
        selected(query(order(:take)))=.true.
      end if
      do i=1,size(query)
        if(.not.selected(query(i))) cycle
        self%transduction_(query(i))=prediction(i); self%labeled_iter_(query(i))=self%n_iter_
      end do
      labeled=labeled.or.selected
      deallocate(confidence,prediction)
      if(.not.any(selected)) then
        self%termination_condition_='no_change'; exit
      end if
    end do
    if(self%n_iter_==self%max_iter) self%termination_condition_='max_iter'
    if(all(labeled)) self%termination_condition_='all_labeled'
    train=pack(ids,labeled)
    ! The source always refits once more, including no-change/zero-iteration fits.
    if(present(stored))then
      call fit_sparse_base(self%estimator_,sparse_rows(stored,train),self%transduction_(train))
    else
      call base_fit(self%estimator_,x(train,:),self%transduction_(train))
    endif
    self%classes_=base_classes(self%estimator_); self%fitted_=.true.
  end subroutine

  subroutine check_query(self,x)
    class(self_training_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    call require(self%fitted_,'self-training classifier is not fitted')
    call require(size(x,1)>0.and.size(x,2)>0,'X must be nonempty')
    call require(size(x,2)==self%n_features_in_,'self-training feature count mismatch')
  end subroutine

  function self_proba(self,x) result(prob)
    class(self_training_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prob(:,:)
    call check_query(self,x); prob=base_proba(self%estimator_,x)
  end function

  function self_log_proba(self,x) result(prob)
    class(self_training_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prob(:,:)
    integer :: i,j
    call check_query(self,x)
    call require(supports_probability(self%estimator_),'self-training estimator has no predict_log_proba')
    select type(model=>self%estimator_)
    type is(categorical_nb)
      prob=model%predict_log_proba(x);return
    type is(gaussian_nb)
      prob=model%predict_log_proba(x);return
    class is(multinomial_nb)
      prob=model%predict_log_proba(x);return
    type is(mlp_classifier)
      prob=model%predict_log_proba(x);return
    type is(sgd_classifier)
      prob=model%predict_log_proba(x);return
    type is(gradient_boosting_classifier)
      prob=model%predict_log_proba(x);return
    type is(adaboost_classifier)
      prob=model%predict_log_proba(x);return
    type is(kneighbors_classifier)
      call require(.false.,'self-training estimator has no predict_log_proba')
    type is(hist_gradient_boosting_classifier)
      call require(.false.,'self-training estimator has no predict_log_proba')
    end select
    prob=base_proba(self%estimator_,x)
    do j=1,size(prob,2)
      do i=1,size(prob,1)
        if(ieee_is_nan(prob(i,j)))cycle
        if(prob(i,j)>0)then
          prob(i,j)=log(prob(i,j))
        else
          prob(i,j)=ieee_value(0._dp,ieee_negative_inf)
        end if
      end do
    end do
  end function

  function self_predict(self,x) result(labels)
    class(self_training_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: labels(size(x,1))
    call check_query(self,x)
    labels=predict_labels(self%estimator_,x)
  end function

  function self_decision(self,x) result(values)
    class(self_training_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: values(:,:)
    call check_query(self,x)
    call require(base_decision(self%estimator_),'self-training estimator has no decision_function')
    values=decisions(self%estimator_,x)
  end function

  real(dp) function self_score(self,x,y,sample_weight) result(value)
    class(self_training_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function

  logical function sparse_self_supported(model)result(ok)
    class(*),intent(in)::model
    ok=sparse_leaf_supported(model,.true.)
    select type(model)
    class is(ridge_classifier);ok=.true.
    end select
  end function
  subroutine fit_sparse_base(model,x,y)
    class(*),intent(inout)::model
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    select type(model)
    class is(ridge_classifier);call model%fit(x,y)
    class default;call sparse_train_classifier(model,x,y)
    end select
  end subroutine
  function probability_sparse_base(model,x)result(values)
    class(*),intent(in)::model
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    call require(supports_probability(model),'self-training estimator has no predict_proba')
    values=sparse_probabilities(model,x)
  end function
  subroutine check_query_csr(self,x)
    class(self_training_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    call require(self%fitted_,'self-training classifier is not fitted')
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'X must be nonempty')
    call require(x%n_cols==self%n_features_in_,'self-training feature count mismatch')
  end subroutine
  function self_proba_csr(self,x)result(values)
    class(self_training_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    call check_query_csr(self,x);values=probability_sparse_base(self%estimator_,x)
  end function
  function self_log_proba_csr(self,x)result(values)
    class(self_training_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    integer::i,j
    call check_query_csr(self,x)
    call require(supports_probability(self%estimator_),'self-training estimator has no predict_log_proba')
    select type(model=>self%estimator_)
    class is(multinomial_nb);values=model%predict_log_proba(x);return
    type is(mlp_classifier);values=model%predict_log_proba(x);return
    type is(sgd_classifier);values=model%predict_log_proba(x);return
    type is(gradient_boosting_classifier);values=model%predict_log_proba(x);return
    type is(adaboost_classifier);values=model%predict_log_proba(x);return
    type is(kneighbors_classifier)
      call require(.false.,'self-training estimator has no predict_log_proba')
    end select
    values=probability_sparse_base(self%estimator_,x)
    do j=1,size(values,2)
      do i=1,size(values,1)
        if(ieee_is_nan(values(i,j)))cycle
        if(values(i,j)>0)then
          values(i,j)=log(values(i,j))
        else
          values(i,j)=ieee_value(0._dp,ieee_negative_inf)
        endif
      enddo
    enddo
  end function
  function self_predict_csr(self,x)result(values)
    class(self_training_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::values(:)
    call check_query_csr(self,x)
    select type(model=>self%estimator_)
    class is(ridge_classifier);values=model%predict(x)
    class default;values=sparse_labels(model,x)
    end select
  end function
  function self_decision_csr(self,x)result(values)
    class(self_training_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    call check_query_csr(self,x)
    call require(base_decision(self%estimator_),'self-training estimator has no decision_function')
    select type(model=>self%estimator_)
    class is(ridge_classifier);values=model%decision_function(x)
    class default;values=sparse_decisions(model,x)
    end select
  end function
  real(dp)function self_score_csr(self,x,y,sample_weight)result(value)
    class(self_training_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  function self_proba_csc(self,x)result(values)
    class(self_training_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    values=self_proba_csr(self,csr_from_csc(x))
  end function
  function self_log_proba_csc(self,x)result(values)
    class(self_training_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    values=self_log_proba_csr(self,csr_from_csc(x))
  end function
  function self_predict_csc(self,x)result(values)
    class(self_training_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,allocatable::values(:)
    values=self_predict_csr(self,csr_from_csc(x))
  end function
  function self_decision_csc(self,x)result(values)
    class(self_training_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    values=self_decision_csr(self,csr_from_csc(x))
  end function
  real(dp)function self_score_csc(self,x,y,sample_weight)result(value)
    class(self_training_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=self_score_csr(self,csr_from_csc(x),y,sample_weight)
  end function
end module
