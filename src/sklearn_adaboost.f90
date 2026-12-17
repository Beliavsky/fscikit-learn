! SAMME contracts: sklearn 1.6.1 ensemble/_weight_boosting.py (BSD).
! Weighted CART and NumPy 2.2.6 reduction association; retained BSD notices.
module sklearn_adaboost
  use sklearn_common, only: dp,require,check_x,check_xy,unique_labels
  use sklearn_tree_features,only:feature_count_control,sample_count_control
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csc_from_csr,csr_from_csc
  use sklearn_libsvm_sparse,only:sparse_rows
  use sklearn_tree,only:prepare_tree_queries,prepare_tree_training_csc
  use sklearn_tree, only: decision_tree_classifier
  use sklearn_legacy_rng, only: legacy_random_state
  use sklearn_ieee_math, only: ieee_difference,ieee_product,ieee_quotient,ieee_argmax
  use, intrinsic :: iso_fortran_env, only: real32
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan, &
    ieee_positive_inf,ieee_negative_inf
  implicit none
  private
  public :: adaboost_classifier
  type :: adaboost_classifier
    integer :: n_estimators=50,n_estimators_=0,n_classes_=0,n_features_in_=0
    real(dp) :: learning_rate=1
    integer, allocatable :: classes_(:),stump_feature_(:),stump_left_(:),stump_right_(:)
    real(dp), allocatable :: stump_threshold_(:),estimator_weights_(:),estimator_errors_(:),feature_importances_(:)
    integer :: random_state=0,max_depth=1,min_samples_split=2,min_samples_leaf=1,max_features=0,tree_random_state=0
    character(16) :: criterion='gini',splitter='best'
    real(dp) :: min_impurity_decrease=0
    type(decision_tree_classifier) :: estimator_
    type(decision_tree_classifier), allocatable :: estimators_(:)
    integer::max_leaf_nodes=0
    real(dp)::ccp_alpha=0,min_weight_fraction_leaf=0
    type(feature_count_control),private::feature_control_
    type(sample_count_control),private::leaf_control_,split_control_
    type(decision_tree_classifier),private::prototype_
  contains
    procedure,private::features_integer=>ada_features_integer,features_real=>ada_features_real,features_name=>ada_features_name
    generic::set_max_features=>features_integer,features_real,features_name
    procedure,private::leaf_integer=>ada_leaf_integer,leaf_real=>ada_leaf_real
    procedure,private::split_integer=>ada_split_integer,split_real=>ada_split_real
    generic::set_min_samples_leaf=>leaf_integer,leaf_real
    generic::set_min_samples_split=>split_integer,split_real
    procedure,private::ada_fit_dense=>ada_fit,ada_fit_csr=>ada_fit_csr,ada_fit_csc=>ada_fit_csc
    generic::fit=>ada_fit_dense,ada_fit_csr,ada_fit_csc
    procedure,private::ada_decision_dense=>ada_decision,ada_decision_csr=>ada_decision_csr
    generic::decision_function=>ada_decision_dense,ada_decision_csr
    procedure,private::ada_predict_dense=>ada_predict,ada_predict_csr=>ada_predict_csr
    generic::predict=>ada_predict_dense,ada_predict_csr
    procedure,private::ada_proba_dense=>ada_proba,ada_proba_csr=>ada_proba_csr
    generic::predict_proba=>ada_proba_dense,ada_proba_csr
    procedure,private::ada_log_proba_dense=>ada_log_proba,ada_log_proba_csr=>ada_log_proba_csr
    generic::predict_log_proba=>ada_log_proba_dense,ada_log_proba_csr
    procedure,private::ada_score_dense=>ada_score,ada_score_csr=>ada_score_csr
    generic::score=>ada_score_dense,ada_score_csr
    procedure,private::ada_staged_decision_dense=>ada_staged_decision,ada_staged_decision_csr=>ada_staged_decision_csr
    generic::staged_decision_function=>ada_staged_decision_dense,ada_staged_decision_csr
    procedure,private::ada_staged_predict_dense=>ada_staged_predict,ada_staged_predict_csr=>ada_staged_predict_csr
    generic::staged_predict=>ada_staged_predict_dense,ada_staged_predict_csr
    procedure,private::ada_staged_proba_dense=>ada_staged_proba,ada_staged_proba_csr=>ada_staged_proba_csr
    generic::staged_predict_proba=>ada_staged_proba_dense,ada_staged_proba_csr
    procedure,private::ada_staged_score_dense=>ada_staged_score,ada_staged_score_csr=>ada_staged_score_csr
    generic::staged_score=>ada_staged_score_dense,ada_staged_score_csr
  end type
contains
  subroutine ada_features_integer(self,value)
    class(adaboost_classifier),intent(inout)::self
    integer,intent(in)::value
    call self%prototype_%set_max_features(value)
    self%max_features=value
    call self%feature_control_%reset()
  end subroutine
  subroutine ada_features_real(self,value)
    class(adaboost_classifier),intent(inout)::self
    real(dp),intent(in)::value
    call self%prototype_%set_max_features(value)
    self%max_features=0
    call self%feature_control_%set(value)
  end subroutine
  subroutine ada_features_name(self,value)
    class(adaboost_classifier),intent(inout)::self
    character(*),intent(in)::value
    call self%prototype_%set_max_features(value)
    self%max_features=0
    call self%feature_control_%set(value)
  end subroutine
  subroutine ada_leaf_integer(self,value)
    class(adaboost_classifier),intent(inout)::self
    integer,intent(in)::value
    call self%prototype_%set_min_samples_leaf(value)
    self%min_samples_leaf=value
    call self%leaf_control_%reset()
  end subroutine
  subroutine ada_leaf_real(self,value)
    class(adaboost_classifier),intent(inout)::self
    real(dp),intent(in)::value
    call self%prototype_%set_min_samples_leaf(value)
    self%min_samples_leaf=0
    call self%leaf_control_%set(value)
  end subroutine
  subroutine ada_split_integer(self,value)
    class(adaboost_classifier),intent(inout)::self
    integer,intent(in)::value
    call self%prototype_%set_min_samples_split(value)
    self%min_samples_split=value
    call self%split_control_%reset()
  end subroutine
  subroutine ada_split_real(self,value)
    class(adaboost_classifier),intent(inout)::self
    real(dp),intent(in)::value
    call self%prototype_%set_min_samples_split(value)
    self%min_samples_split=0
    call self%split_control_%set(value)
  end subroutine
  real(dp) function plus(a,b) result(value)
    real(dp), intent(in) :: a,b
    value=ieee_difference(a,-b)
  end function
  recursive real(dp) function numpy_sum(values) result(total)
    real(dp), intent(in) :: values(:)
    real(dp) :: partial(8)
    integer :: n,i,j,whole,split
    n=size(values);total=0
    if(n==0) return
    if(n<8) then
      total=-0._dp
      do i=1,n
        total=plus(total,values(i))
      end do
    else if(n<=128) then
      partial=values(:8);whole=n-mod(n,8)
      do i=9,whole,8
        do j=1,8
          partial(j)=plus(partial(j),values(i+j-1))
        end do
      end do
      total=plus(plus(plus(partial(1),partial(2)),plus(partial(3),partial(4))), &
        plus(plus(partial(5),partial(6)),plus(partial(7),partial(8))))
      do i=whole+1,n
        total=plus(total,values(i))
      end do
    else
      split=n/2;split=split-mod(split,8)
      total=plus(numpy_sum(values(:split)),numpy_sum(values(split+1:)))
    end if
  end function
  real(dp) function quiet_exp(value) result(answer)
    real(dp), intent(in) :: value
    if(ieee_is_nan(value)) then
      answer=value
    else if(value>log(huge(value))) then
      answer=ieee_value(0._dp,ieee_positive_inf)
    else
      answer=exp(value)
    end if
  end function
  subroutine ada_fit(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(adaboost_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call ada_fit_core(self,x,y,sample_weight,random_state=random_state)
  end subroutine
  subroutine ada_fit_core(self,x,y,sample_weight,sparse_design,sparse_query,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(adaboost_classifier), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    type(csc_matrix),optional,intent(in)::sparse_design
    type(csr_matrix),optional,intent(in)::sparse_query
    type(legacy_random_state),target::local_rng
    type(legacy_random_state),pointer::rng
    real(dp), allocatable :: data(:,:),w(:)
    integer, allocatable :: prediction(:)
    logical, allocatable :: positive(:),incorrect(:)
    real(dp) :: error,weight,total,delta,log_weight
    integer :: n,p,k,i,t,left,right,min_leaf,min_split,nf
    if(.not.present(sparse_design))call check_xy(x,size(y))
    n=size(y);p=size(x,2)
    call require(self%n_estimators>0,'AdaBoost n_estimators must be positive')
    if(.not.present(random_state))call require(self%random_state>=0,'AdaBoost random_state must be nonnegative')
    call require(ieee_is_finite(self%learning_rate),'nonfinite AdaBoost learning rate')
    call require(self%learning_rate>0,'AdaBoost learning rate must be positive')
    call require(self%max_depth>=1.and.(self%min_samples_split>=2.or.self%split_control_%fractional(self%min_samples_split)).and. &
      (self%min_samples_leaf>=1.or.self%leaf_control_%fractional(self%min_samples_leaf)), &
      'invalid AdaBoost CART size controls')
    call require(self%max_features>=0,'invalid AdaBoost CART max_features')
    call require(any(self%criterion==['gini    ','entropy ','log_loss']),'invalid AdaBoost CART criterion')
    call require(self%splitter=='best'.or.self%splitter=='random','invalid AdaBoost CART splitter')
    call require(ieee_is_finite(self%min_impurity_decrease),'AdaBoost CART impurity decrease must be finite')
    call require(self%min_impurity_decrease>=0,'negative AdaBoost CART impurity decrease')
    if(.not.present(sparse_design)) &
      call require(maxval(abs(x))<=real(huge(1._real32),dp),'AdaBoost input exceeds float32 range')
    min_leaf=self%leaf_control_%resolve(self%min_samples_leaf,size(y),1,.false.)
    min_split=self%split_control_%resolve(self%min_samples_split,size(y),2,.true.)
    nf=self%feature_control_%resolve(self%max_features,size(x,2),.false.)
    call require(self%max_leaf_nodes==0.or.self%max_leaf_nodes>=2,'AdaBoost max_leaf_nodes must be zero or at least two')
    call require(ieee_is_finite(self%ccp_alpha),'AdaBoost ccp_alpha must be finite')
    call require(self%ccp_alpha>=0,'AdaBoost ccp_alpha must be nonnegative')
    call require(ieee_is_finite(self%min_weight_fraction_leaf),'AdaBoost weighted leaf fraction must be finite')
    call require(self%min_weight_fraction_leaf>=0.and.self%min_weight_fraction_leaf<=.5_dp,'AdaBoost weighted leaf fraction must be in [0,.5]')
    self%classes_=unique_labels(y);k=size(self%classes_);w=spread(1._dp,1,n)
    if(present(sample_weight)) then
      call require(size(sample_weight)==n,'AdaBoost sample weight count mismatch')
      call require(all(ieee_is_finite(sample_weight)),'nonfinite AdaBoost sample weights')
      call require(all(sample_weight>=0),'negative AdaBoost sample weights');w=sample_weight
    end if
    call require(maxval(w)>0,'AdaBoost needs positive total sample weight')
    total=numpy_sum(w)
    if(.not.ieee_is_finite(total)) then
      ! Preserve the existing native weight-scale correction when the source
      ! normalization would turn every finite weight into zero.
      w=w/maxval(w);total=numpy_sum(w)
    end if
    w=w/total;positive=w>0
    if(.not.present(sparse_design))data=real(real(x,real32),dp)
    if(allocated(self%stump_feature_)) deallocate(self%stump_feature_,self%stump_left_,self%stump_right_, &
      self%stump_threshold_,self%estimator_weights_,self%estimator_errors_,self%feature_importances_)
    if(allocated(self%estimators_)) deallocate(self%estimators_)
    allocate(self%estimators_(self%n_estimators))
    self%estimator_=self%prototype_
    self%estimator_%max_depth=self%max_depth;self%estimator_%min_samples_split=self%min_samples_split
    self%estimator_%min_samples_leaf=self%min_samples_leaf;self%estimator_%max_features=self%max_features
    self%estimator_%criterion=self%criterion;self%estimator_%random_thresholds=self%splitter=='random'
    self%estimator_%min_impurity_decrease=self%min_impurity_decrease
    self%estimator_%random_state=self%tree_random_state
    self%estimator_%max_leaf_nodes=self%max_leaf_nodes;self%estimator_%ccp_alpha=self%ccp_alpha
    self%estimator_%min_weight_fraction_leaf=self%min_weight_fraction_leaf
    allocate(self%stump_feature_(self%n_estimators),self%stump_left_(self%n_estimators), &
      self%stump_right_(self%n_estimators),self%stump_threshold_(self%n_estimators))
    self%stump_feature_=0;self%stump_left_=self%classes_(1);self%stump_right_=self%classes_(1);self%stump_threshold_=0
    self%estimator_weights_=spread(0._dp,1,self%n_estimators)
    self%estimator_errors_=spread(1._dp,1,self%n_estimators);self%feature_importances_=spread(0._dp,1,p)
    self%n_estimators_=0;self%n_features_in_=p;self%n_classes_=k
    if(present(random_state))then
      rng=>random_state
    else
      call local_rng%seed(self%random_state);rng=>local_rng
    end if
    do t=1,self%n_estimators
      where(positive) w=max(w,epsilon(1._dp))
      where(.not.positive) w=0
      self%estimators_(t)=self%estimator_
      self%estimators_(t)%random_state=rng%integer_index(2147483647)-1
      if(present(sparse_design))then
        call self%estimators_(t)%fit(sparse_design,y,w)
        prediction=self%estimators_(t)%predict(sparse_query)
      else
        call self%estimators_(t)%fit(data,y,w)
        prediction=self%estimators_(t)%predict(data)
      end if
      incorrect=prediction/=y
      error=numpy_sum(merge(w,0._dp,incorrect))/numpy_sum(w)
      if(error>0) then
        if(error>=1-1._dp/k) then
          call require(t>1,'AdaBoost weak learner is no better than random guessing');exit
        end if
        weight=ieee_product(self%learning_rate,log((1-error)/error)+log(real(k-1,dp)))
      else
        weight=1
      end if
      self%stump_feature_(t)=self%estimators_(t)%nodes_(1)%feature
      self%stump_threshold_(t)=self%estimators_(t)%nodes_(1)%threshold
      left=self%estimators_(t)%nodes_(1)%left;right=self%estimators_(t)%nodes_(1)%right
      if(left==0) then
        left=1;right=1
      end if
      self%stump_left_(t)=self%classes_(ieee_argmax(self%estimators_(t)%nodes_(left)%probability))
      self%stump_right_(t)=self%classes_(ieee_argmax(self%estimators_(t)%nodes_(right)%probability))
      self%estimator_weights_(t)=weight;self%estimator_errors_(t)=error;self%n_estimators_=t
      if(error<=0) exit
      if(t<self%n_estimators) then
        do i=1,n
          log_weight=ieee_value(0._dp,ieee_negative_inf)
          if(w(i)>0) log_weight=log(w(i))
          delta=ieee_product(weight,merge(1._dp,0._dp,incorrect(i)))
          delta=ieee_product(delta,merge(1._dp,0._dp,w(i)>0))
          w(i)=quiet_exp(plus(log_weight,delta))
        end do
      end if
      total=numpy_sum(w)
      if(.not.ieee_is_finite(total)) exit
      if(total<=0) exit
      if(t<self%n_estimators) w=w/total
    end do
    self%estimators_=self%estimators_(:self%n_estimators_)
    do t=1,self%n_estimators_
      do i=1,p
        self%feature_importances_(i)=plus(self%feature_importances_(i), &
          ieee_product(self%estimator_weights_(t),self%estimators_(t)%feature_importances_(i)))
      end do
    end do
    total=numpy_sum(self%estimator_weights_)
    do i=1,p
      self%feature_importances_(i)=ieee_quotient(self%feature_importances_(i),total)
    end do
  end subroutine

  subroutine prediction_data(self,x)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    call require(self%n_estimators_>0,'AdaBoost is not fitted');call check_x(x)
    call require(size(x,2)==self%n_features_in_,'AdaBoost feature count mismatch')
    if(self%n_classes_>1) then
      call require(maxval(abs(x))<=real(huge(1._real32),dp),'AdaBoost input exceeds float32 range')
    end if
  end subroutine
  subroutine accumulate_votes(self,x,t,full,first)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: t
    real(dp), intent(inout) :: full(:,:)
    logical, intent(in) :: first
    integer, allocatable :: prediction(:)
    real(dp) :: contribution
    integer :: c,i
    prediction=self%estimators_(t)%predict(x)
    do c=1,self%n_classes_
      do i=1,size(x,1)
        if(prediction(i)==self%classes_(c)) then
          contribution=self%estimator_weights_(t)
        else
          contribution=ieee_product(-1._dp/(self%n_classes_-1),self%estimator_weights_(t))
        end if
        if(first) then
          full(i,c)=contribution
        else
          full(i,c)=plus(full(i,c),contribution)
        end if
      end do
    end do
  end subroutine
  function normalize_votes(self,full,total) result(scores)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: full(:,:),total
    real(dp), allocatable :: scores(:,:)
    integer :: c,i
    if(self%n_classes_==2) then
      allocate(scores(size(full,1),1))
      do i=1,size(full,1)
        scores(i,1)=ieee_difference(ieee_quotient(full(i,2),total),ieee_quotient(full(i,1),total))
      end do
    else
      allocate(scores(size(full,1),size(full,2)))
      do c=1,size(full,2)
        do i=1,size(full,1)
          scores(i,c)=ieee_quotient(full(i,c),total)
        end do
      end do
    end if
  end function
  function ada_scores(self,x) result(scores)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: scores(:,:),full(:,:)
    integer :: t
    call prediction_data(self,x)
    if(self%n_classes_==1) then
      allocate(scores(size(x,1),1));scores=0;return
    end if
    allocate(full(size(x,1),self%n_classes_));full=0
    do t=1,self%n_estimators_
      call accumulate_votes(self,x,t,full,.false.)
    end do
    scores=normalize_votes(self,full,numpy_sum(self%estimator_weights_))
  end function

  function ada_decision(self,x) result(scores)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: scores(:,:)
    scores=ada_scores(self,x)
  end function
  function labels_from_scores(self,scores) result(y)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: scores(:,:)
    integer, allocatable :: y(:)
    integer :: i
    if(self%n_classes_==2) then
      allocate(y(size(scores,1)));y=self%classes_(1)
      do i=1,size(y)
        if(ieee_is_nan(scores(i,1))) cycle
        if(scores(i,1)>0) y(i)=self%classes_(2)
      end do
    else
      allocate(y(size(scores,1)))
      do i=1,size(y)
        y(i)=self%classes_(ieee_argmax(scores(i,:)))
      end do
    end if
  end function
  function proba_from_scores(self,scores) result(prob)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: scores(:,:)
    real(dp), allocatable :: prob(:,:)
    real(dp) :: maximum,total
    integer :: i
    if(self%n_classes_==1) then
      allocate(prob(size(scores,1),1));prob=1;return
    else if(self%n_classes_==2) then
      allocate(prob(size(scores,1),2));prob(:,1)=-scores(:,1)/2;prob(:,2)=scores(:,1)/2
    else
      prob=scores/(self%n_classes_-1)
    end if
    do i=1,size(prob,1)
      if(any(ieee_is_nan(prob(i,:)))) then
        prob(i,:)=ieee_value(0._dp,ieee_quiet_nan)
      else
        maximum=maxval(prob(i,:));prob(i,:)=exp(prob(i,:)-maximum)
        total=numpy_sum(prob(i,:));prob(i,:)=prob(i,:)/total
      end if
    end do
  end function
  function ada_predict(self,x) result(y)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: y(:)
    y=labels_from_scores(self,self%decision_function(x))
  end function
  function ada_proba(self,x) result(prob)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prob(:,:)
    call require(self%n_estimators_>0,'AdaBoost is not fitted')
    if(self%n_classes_==1) then
      allocate(prob(size(x,1),1));prob=1
    else
      prob=proba_from_scores(self,self%decision_function(x))
    end if
  end function
  function ada_log_proba(self,x) result(prob)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prob(:,:)
    integer :: i,j
    prob=self%predict_proba(x)
    do j=1,size(prob,2)
      do i=1,size(prob,1)
        if(ieee_is_nan(prob(i,j))) cycle
        if(prob(i,j)==0) then
          prob(i,j)=ieee_value(0._dp,ieee_negative_inf)
        else
          prob(i,j)=log(prob(i,j))
        end if
      end do
    end do
  end function
  real(dp) function accuracy(y,prediction,sample_weight) result(value)
    integer, intent(in) :: y(:),prediction(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp), allocatable :: terms(:)
    real(dp) :: total
    integer :: i
    call require(size(y)==size(prediction),'AdaBoost score target count mismatch')
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y),'AdaBoost score weight count mismatch')
      total=numpy_sum(sample_weight)
      if(ieee_is_nan(total)) then
        value=total;return
      end if
      call require(total/=0,'AdaBoost score weights sum to zero')
      allocate(terms(size(y)))
      do i=1,size(y)
        terms(i)=ieee_product(sample_weight(i),merge(1._dp,0._dp,y(i)==prediction(i)))
      end do
      value=ieee_quotient(numpy_sum(terms),total)
    else
      value=real(count(y==prediction),dp)/size(y)
    end if
  end function
  real(dp) function ada_score(self,x,y,sample_weight) result(value)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    value=accuracy(y,self%predict(x),sample_weight)
  end function

  function ada_staged_decision(self,x) result(scores)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: scores(:,:,:),full(:,:)
    real(dp) :: total
    integer :: t,channels
    call prediction_data(self,x);channels=self%n_classes_
    if(channels==2) channels=1
    allocate(scores(size(x,1),channels,self%n_estimators_));scores=0
    if(self%n_classes_==1) return
    allocate(full(size(x,1),self%n_classes_));full=0;total=0
    do t=1,self%n_estimators_
      call accumulate_votes(self,x,t,full,t==1);total=plus(total,self%estimator_weights_(t))
      scores(:,:,t)=normalize_votes(self,full,total)
    end do
  end function
  function ada_staged_predict(self,x) result(y)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: y(:,:)
    real(dp), allocatable :: scores(:,:,:)
    integer :: t
    scores=self%staged_decision_function(x); allocate(y(size(x,1),self%n_estimators_))
    do t=1,self%n_estimators_
      y(:,t)=labels_from_scores(self,scores(:,:,t))
    end do
  end function
  function ada_staged_proba(self,x) result(prob)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prob(:,:,:),scores(:,:,:)
    integer :: t
    scores=self%staged_decision_function(x); allocate(prob(size(x,1),self%n_classes_,self%n_estimators_))
    do t=1,self%n_estimators_
      prob(:,:,t)=proba_from_scores(self,scores(:,:,t))
    end do
  end function
  function ada_staged_score(self,x,y,sample_weight) result(values)
    class(adaboost_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp), allocatable :: values(:)
    integer, allocatable :: predictions(:,:)
    integer :: t
    predictions=self%staged_predict(x);allocate(values(self%n_estimators_))
    do t=1,self%n_estimators_
      values(t)=accuracy(y,predictions(:,t),sample_weight)
    end do
  end function
  subroutine ada_fit_csr(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(adaboost_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csr_matrix)::raw,query
    type(csc_matrix)::design
    real(dp),allocatable::dummy(:,:)
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'AdaBoost sparse features must be nonempty')
    call require(x%n_rows==size(y),'X and y sample counts differ')
    raw=x
    design=prepare_tree_training_csc(csc_from_csr(x),size(y))
    query=prepare_tree_queries(raw)
    call require(all(ieee_is_finite(query%data)),'AdaBoost sparse features must be finite after float32 conversion')
    allocate(dummy(0,x%n_cols))
    call ada_fit_core(self,dummy,y,sample_weight,design,query,random_state=random_state)
  end subroutine
  subroutine ada_fit_csc(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(adaboost_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csr_matrix)::raw,query
    type(csc_matrix)::design
    real(dp),allocatable::dummy(:,:)
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'AdaBoost sparse features must be nonempty')
    call require(x%n_rows==size(y),'X and y sample counts differ')
    raw=csr_from_csc(x)
    design=prepare_tree_training_csc(x,size(y))
    query=prepare_tree_queries(raw)
    call require(all(ieee_is_finite(query%data)),'AdaBoost sparse features must be finite after float32 conversion')
    allocate(dummy(0,x%n_cols))
    call ada_fit_core(self,dummy,y,sample_weight,design,query,random_state=random_state)
  end subroutine
  subroutine accumulate_votes_csr(self,x,t,full,first)
    class(adaboost_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    integer, intent(in) :: t
    real(dp), intent(inout) :: full(:,:)
    logical, intent(in) :: first
    integer, allocatable :: prediction(:)
    real(dp) :: contribution
    integer :: c,i
    prediction=self%estimators_(t)%predict(x,check_input=.false.)
    do c=1,self%n_classes_
      do i=1,x%n_rows
        if(prediction(i)==self%classes_(c)) then
          contribution=self%estimator_weights_(t)
        else
          contribution=ieee_product(-1._dp/(self%n_classes_-1),self%estimator_weights_(t))
        end if
        if(first) then
          full(i,c)=contribution
        else
          full(i,c)=plus(full(i,c),contribution)
        end if
      end do
    end do
  end subroutine
  function ada_scores_csr(self,x) result(scores)
    class(adaboost_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    real(dp), allocatable :: scores(:,:),full(:,:)
    integer :: t
    type(csr_matrix)::query
    query=prediction_data_csr(self,x)
    if(self%n_classes_==1) then
      allocate(scores(x%n_rows,1));scores=0;return
    end if
    allocate(full(x%n_rows,self%n_classes_));full=0
    do t=1,self%n_estimators_
      call accumulate_votes_csr(self,query,t,full,.false.)
    end do
    scores=normalize_votes(self,full,numpy_sum(self%estimator_weights_))
  end function
  function ada_decision_csr(self,x) result(scores)
    class(adaboost_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    real(dp), allocatable :: scores(:,:)
    scores=ada_scores_csr(self,x)
  end function
  function ada_predict_csr(self,x) result(y)
    class(adaboost_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    integer, allocatable :: y(:)
    y=labels_from_scores(self,self%decision_function(x))
  end function
  function ada_proba_csr(self,x) result(prob)
    class(adaboost_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    real(dp), allocatable :: prob(:,:)
    call require(self%n_estimators_>0,'AdaBoost is not fitted')
    if(self%n_classes_==1) then
      allocate(prob(x%n_rows,1));prob=1
    else
      prob=proba_from_scores(self,self%decision_function(x))
    end if
  end function
  function ada_log_proba_csr(self,x) result(prob)
    class(adaboost_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    real(dp), allocatable :: prob(:,:)
    integer :: i,j
    prob=self%predict_proba(x)
    do j=1,size(prob,2)
      do i=1,size(prob,1)
        if(ieee_is_nan(prob(i,j))) cycle
        if(prob(i,j)==0) then
          prob(i,j)=ieee_value(0._dp,ieee_negative_inf)
        else
          prob(i,j)=log(prob(i,j))
        end if
      end do
    end do
  end function
  real(dp) function ada_score_csr(self,x,y,sample_weight) result(value)
    class(adaboost_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    value=accuracy(y,self%predict(x),sample_weight)
  end function
  function ada_staged_decision_csr(self,x) result(scores)
    class(adaboost_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    real(dp), allocatable :: scores(:,:,:),full(:,:)
    real(dp) :: total
    integer :: t,channels
    type(csr_matrix)::query
    query=prediction_data_csr(self,x);channels=self%n_classes_
    if(channels==2) channels=1
    allocate(scores(x%n_rows,channels,self%n_estimators_));scores=0
    if(self%n_classes_==1) return
    allocate(full(x%n_rows,self%n_classes_));full=0;total=0
    do t=1,self%n_estimators_
      call accumulate_votes_csr(self,query,t,full,t==1);total=plus(total,self%estimator_weights_(t))
      scores(:,:,t)=normalize_votes(self,full,total)
    end do
  end function
  function ada_staged_predict_csr(self,x) result(y)
    class(adaboost_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    integer, allocatable :: y(:,:)
    real(dp), allocatable :: scores(:,:,:)
    integer :: t
    scores=self%staged_decision_function(x); allocate(y(x%n_rows,self%n_estimators_))
    do t=1,self%n_estimators_
      y(:,t)=labels_from_scores(self,scores(:,:,t))
    end do
  end function
  function ada_staged_proba_csr(self,x) result(prob)
    class(adaboost_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    real(dp), allocatable :: prob(:,:,:),scores(:,:,:)
    integer :: t
    scores=self%staged_decision_function(x); allocate(prob(x%n_rows,self%n_classes_,self%n_estimators_))
    do t=1,self%n_estimators_
      prob(:,:,t)=proba_from_scores(self,scores(:,:,t))
    end do
  end function
  function ada_staged_score_csr(self,x,y,sample_weight) result(values)
    class(adaboost_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp), allocatable :: values(:)
    integer, allocatable :: predictions(:,:)
    integer :: t
    predictions=self%staged_predict(x);allocate(values(self%n_estimators_))
    do t=1,self%n_estimators_
      values(t)=accuracy(y,predictions(:,t),sample_weight)
    end do
  end function
  function prediction_data_csr(self,x)result(query)
    class(adaboost_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::query
    call require(self%n_estimators_>0,'AdaBoost is not fitted')
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'AdaBoost sparse query must be nonempty')
    call require(x%n_cols==self%n_features_in_,'AdaBoost feature count mismatch')
    call require(all(ieee_is_finite(x%data)),'AdaBoost sparse features must be finite')
    query=x
    if(self%n_classes_>1)then
      query=prepare_tree_queries(x)
      call require(all(ieee_is_finite(query%data)),'AdaBoost sparse features must be finite after float32 conversion')
    end if
  end function
end module
