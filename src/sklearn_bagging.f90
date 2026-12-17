! Bagging: sklearn 1.6.1 ensemble/_bagging.py and _base.py (BSD-3-Clause).
! Native dense/CSR adaptation; see THIRD_PARTY_NOTICES.md and LICENSES.
module sklearn_bagging
  use sklearn_gp_classification,only:gaussian_process_classifier
  use sklearn_bagging_joint,only:bagging_joint_supported,bagging_joint_fit,bagging_joint_predict
  use sklearn_metrics,only:r2_score
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use sklearn_libsvm_sparse,only:sparse_rows
  use sklearn_sparse_indexing,only:csr_columns
  use sklearn_sparse_leaf_dispatch,only:sparse_train_classifier,sparse_train_regressor, &
    sparse_labels,sparse_regression,sparse_probabilities,sparse_leaf_supported,sparse_decisions
  use sklearn_classic_gradient_boosting,only:reset_boosting_fit
  use sklearn_sgd_clone, only: reset_sgd_fit
  use sklearn_composite_scores, only: score_weights,regression_score
  use sklearn_weighted_linear, only: weighted_linear
  use sklearn_discriminant_analysis,only:quadratic_discriminant_analysis
  use sklearn_common, only: dp,require,finite_x=>check_x,unique_labels,label_index,dense_svd
  use sklearn_linear_model, only: linear_regression,ridge,elastic_net,perceptron,huber_regressor,fit_huber_column_subset
  use sklearn_naive_bayes,only:gaussian_nb,multinomial_nb,categorical_nb
  use sklearn_neighbors,only:kneighbors_classifier
  use sklearn_adaboost,only:adaboost_classifier
  use sklearn_hist_gradient_boosting,only:hist_gradient_boosting_classifier,reset_hist_boosting_fit
  use sklearn_tree, only: decision_tree_classifier,decision_tree_regressor
  use sklearn_base_dispatch, only: train_classifier,train_regressor,labels,regression,probabilities, &
    base_weighted,base_supported,base_proba,base_classes,seed_base,base_decision,decisions
  use sklearn_legacy_rng, only: legacy_random_state
  use sklearn_bagging_sampling, only: sample_indices
  use sklearn_ieee_math, only: ieee_difference,ieee_product,ieee_quotient,ieee_total,ieee_mean,ieee_argmax
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_negative_inf
  use sklearn_mlp_adapters,only:reset_mlp_fit
  implicit none
  private
  public :: bagging_classifier,bagging_regressor,reset_bagging_fit,bagging_has_decision
  type :: bagging_member
    class(*), allocatable :: estimator
  end type
  type :: index_vector
    integer, allocatable :: values(:)
  end type
  type :: bagging_storage
    integer :: n_estimators=10,max_samples=0,max_features=0,random_state=0
    real(dp) :: max_samples_fraction=0,max_features_fraction=0
    logical :: bootstrap=.true.,bootstrap_features=.false.,warm_start=.false.,oob_score=.false.
    integer :: n_features_in_=0,n_estimators_=0,max_samples_=0,max_features_=0
    real(dp) :: oob_score_=0
    class(*), allocatable :: estimator,estimator_
    type(bagging_member), allocatable :: estimators_(:)
    type(index_vector), allocatable :: estimators_features_(:),estimators_samples_(:)
    integer, allocatable :: seeds_(:)
  end type
  interface
    function bagging_log1p(x)bind(C,name="log1p")result(value)
      use,intrinsic::iso_c_binding,only:c_double
      real(c_double),value::x
      real(c_double)::value
    end function
  end interface
  type, extends(bagging_storage) :: bagging_classifier
    integer, allocatable :: classes_(:)
    integer :: n_classes_=0
    real(dp), allocatable :: oob_decision_function_(:,:)
  contains
    procedure,private::classifier_fit_dense=>classifier_fit,classifier_fit_csr=>classifier_fit_csr,classifier_fit_csc=>classifier_fit_csc
    generic::fit=>classifier_fit_dense,classifier_fit_csr,classifier_fit_csc
    procedure,private::classifier_predict_dense=>classifier_predict,classifier_predict_csr=>classifier_predict_csr
    generic::predict=>classifier_predict_dense,classifier_predict_csr
    procedure,private::classifier_probability_dense=>classifier_probability,classifier_probability_csr=>classifier_probability_csr
    generic::predict_proba=>classifier_probability_dense,classifier_probability_csr
    procedure,private::classifier_log_dense=>classifier_log_proba,classifier_log_csr=>classifier_log_proba_csr
    generic::predict_log_proba=>classifier_log_dense,classifier_log_csr
    procedure,private::classifier_decision_dense=>classifier_decision,classifier_decision_sparse=>classifier_decision_csr
    generic::decision_function=>classifier_decision_dense,classifier_decision_sparse
    procedure,private::classifier_score_dense=>classifier_score,classifier_score_csr=>classifier_score_csr
    generic::score=>classifier_score_dense,classifier_score_csr
  end type
  type, extends(bagging_storage) :: bagging_regressor
    integer::n_outputs_=1
    real(dp), allocatable :: oob_prediction_(:)
  contains
    procedure,private::regressor_fit_dense=>regressor_fit,regressor_fit_csr=>regressor_fit_csr,regressor_fit_csc=>regressor_fit_csc
    generic::fit=>regressor_fit_dense,regressor_fit_csr,regressor_fit_csc,regressor_matrix_fit,regressor_matrix_fit_csr,regressor_matrix_fit_csc
    procedure,private::regressor_matrix_fit,regressor_matrix_fit_csr,regressor_matrix_fit_csc
    procedure,private::regressor_matrix_predict,regressor_matrix_predict_csr,regressor_matrix_score,regressor_matrix_score_csr
    generic::predict_matrix=>regressor_matrix_predict,regressor_matrix_predict_csr
    procedure,private::regressor_predict_dense=>regressor_predict,regressor_predict_csr=>regressor_predict_csr
    generic::predict=>regressor_predict_dense,regressor_predict_csr
    procedure,private::regressor_score_dense=>regressor_score,regressor_score_csr=>regressor_score_csr
    generic::score=>regressor_score_dense,regressor_score_csr,regressor_matrix_score,regressor_matrix_score_csr
  end type
contains
  subroutine copy_bagging_constructor(source,target)
    class(bagging_storage),intent(in)::source
    class(bagging_storage),intent(inout)::target
    target%n_estimators=source%n_estimators;target%max_samples=source%max_samples;target%max_features=source%max_features
    target%max_samples_fraction=source%max_samples_fraction;target%max_features_fraction=source%max_features_fraction
    target%random_state=source%random_state;target%bootstrap=source%bootstrap;target%bootstrap_features=source%bootstrap_features
    target%warm_start=source%warm_start;target%oob_score=source%oob_score
    if(allocated(source%estimator))then
      allocate(target%estimator,source=source%estimator)
      call reset_bagging_base(target%estimator)
    end if
  end subroutine
  subroutine reset_bagging_fit(model)
    class(*),intent(inout)::model
    type(bagging_classifier)::classifier
    type(bagging_regressor)::regressor
    select type(model)
    type is(bagging_classifier)
      call copy_bagging_constructor(model,classifier);model=classifier
    type is(bagging_regressor)
      call copy_bagging_constructor(model,regressor);model=regressor
    end select
  end subroutine
  logical function bagging_has_decision(model)result(ok)
    type(bagging_classifier),intent(in)::model
    ok=.false.
    if(allocated(model%estimators_))then
      if(size(model%estimators_)>0)ok=base_decision(model%estimators_(1)%estimator)
    else if(allocated(model%estimator))then
      ok=base_decision(model%estimator)
    end if
  end function
  subroutine reset_bagging_base(model)
    class(*),intent(inout)::model
    call reset_sgd_fit(model);call reset_boosting_fit(model);call reset_mlp_fit(model);call reset_hist_boosting_fit(model)
  end subroutine
  ! Source's parent validate_data uses ensure_all_finite=False for X.
  subroutine check_xy(x,n)
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: n
    call require(size(x,1)>0.and.size(x,2)>0,'X must be nonempty')
    call require(size(x,1)==n,'X and y sample counts differ')
  end subroutine
  logical function member_has_log(model)result(ok)
    class(*),intent(in)::model
    ok=base_proba(model)
    select type(model)
    type is(gaussian_process_classifier);ok=.false.
    type is(kneighbors_classifier);ok=.false.
    type is(hist_gradient_boosting_classifier);ok=.false.
    end select
  end function
  subroutine probability_log(value)
    real(dp),intent(inout)::value(:,:)
    integer::i,j
    do j=1,size(value,2)
      do i=1,size(value,1)
        if(ieee_is_nan(value(i,j)))cycle
        if(value(i,j)==0)then
          value(i,j)=ieee_value(0._dp,ieee_negative_inf)
        else if(value(i,j)<0)then
          value(i,j)=ieee_value(0._dp,ieee_quiet_nan)
        else
          value(i,j)=log(value(i,j))
        end if
      end do
    end do
  end subroutine
  real(dp) function log_add(a,b)result(value)
    ! NumPy logaddexp scalar contract, including equal infinities and NaNs.
    real(dp),intent(in)::a,b
    real(dp)::difference
    value=ieee_value(0._dp,ieee_quiet_nan)
    if(ieee_is_nan(a).or.ieee_is_nan(b))return
    if(a==b)then
      value=ieee_difference(a,-log(2._dp));return
    end if
    difference=ieee_difference(a,b)
    if(difference>0)then
      value=ieee_difference(a,-bagging_log1p(exp(-difference)))
    else
      value=ieee_difference(b,-bagging_log1p(exp(difference)))
    end if
  end function
  subroutine combine_logs(value,raw,model)
    real(dp),intent(inout)::value(:,:)
    real(dp),intent(in)::raw(:,:)
    class(*),intent(in)::model
    integer,allocatable::classes(:)
    integer::i,j,k
    classes=base_classes(model)
    call require(size(raw,1)==size(value,1).and.size(raw,2)==size(classes),'bagging base log probability shape mismatch')
    call require(all(classes>=0).and.all(classes<size(value,2)),'bagging base returned an invalid encoded class')
    do j=1,size(classes)
      k=j
      if(size(classes)/=size(value,2))k=classes(j)+1
      do i=1,size(value,1)
        value(i,k)=log_add(value(i,k),raw(i,j))
      end do
    end do
  end subroutine
  function classifier_log_proba(self,x)result(value)
    class(bagging_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::value(:,:),raw(:,:)
    integer::b
    call query(self,x)
    if(.not.member_has_log(self%estimator_))then
      value=self%predict_proba(x);call probability_log(value);return
    end if
    allocate(value(size(x,1),self%n_classes_));value=ieee_value(0._dp,ieee_negative_inf)
    do b=1,min(self%n_estimators,size(self%estimators_))
      select type(model=>self%estimators_(b)%estimator)
      class is(quadratic_discriminant_analysis);raw=model%predict_log_proba(x(:,self%estimators_features_(b)%values))
      type is(gaussian_nb);raw=model%predict_log_proba(x(:,self%estimators_features_(b)%values))
      type is(categorical_nb);raw=model%predict_log_proba(x(:,self%estimators_features_(b)%values))
      class is(multinomial_nb);raw=model%predict_log_proba(x(:,self%estimators_features_(b)%values))
      class default
        raw=probabilities(model,x(:,self%estimators_features_(b)%values));call probability_log(raw)
      end select
      call combine_logs(value,raw,self%estimators_(b)%estimator)
    end do
    value=value-log(real(self%n_estimators,dp))
  end function
  function classifier_log_proba_csr(self,x)result(value)
    class(bagging_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:,:),raw(:,:)
    type(csr_matrix)::design
    integer::b
    call query_csr(self,x)
    if(.not.member_has_log(self%estimator_))then
      value=self%predict_proba(x);call probability_log(value);return
    end if
    allocate(value(x%n_rows,self%n_classes_));value=ieee_value(0._dp,ieee_negative_inf)
    do b=1,min(self%n_estimators,size(self%estimators_))
      design=csr_columns(x,self%estimators_features_(b)%values)
      select type(model=>self%estimators_(b)%estimator)
      class is(multinomial_nb);raw=model%predict_log_proba(design)
      class default;raw=sparse_probabilities(model,design);call probability_log(raw)
      end select
      call combine_logs(value,raw,self%estimators_(b)%estimator)
    end do
    value=value-log(real(self%n_estimators,dp))
  end function
  subroutine combine_decisions(value,vector,raw,model)
    real(dp),allocatable,intent(inout)::value(:,:)
    logical,intent(inout)::vector
    real(dp),intent(in)::raw(:,:)
    class(*),intent(in)::model
    real(dp),allocatable::combined(:,:)
    real(dp)::left,right
    logical::raw_vector
    integer::i,j,vr,vc,rr,rc,nr,nc
    raw_vector=size(raw,2)==1
    select type(model)
    type is(adaboost_classifier)
      raw_vector=size(model%classes_)==2
    end select
    if(.not.allocated(value))then
      ! The first Python sum adds scalar zero, including signed-zero behavior.
      allocate(value(size(raw,1),size(raw,2)));value=0;vector=raw_vector
    end if
    if(vector.and.raw_vector)then
      call require(all(shape(value)==shape(raw)),'bagging member decision shape mismatch')
      do i=1,size(value,1)
        value(i,1)=ieee_difference(value(i,1),-raw(i,1))
      end do
      return
    end if
    vr=size(value,1);vc=size(value,2);rr=size(raw,1);rc=size(raw,2)
    if(vector)then
      vr=1;vc=size(value,1)
    end if
    if(raw_vector)then
      rr=1;rc=size(raw,1)
    end if
    call require((vr==rr.or.vr==1.or.rr==1).and.(vc==rc.or.vc==1.or.rc==1),'bagging member decision shape mismatch')
    nr=max(vr,rr);nc=max(vc,rc);allocate(combined(nr,nc))
    do j=1,nc
      do i=1,nr
        if(vector)then
          left=value(min(j,vc),1)
        else
          left=value(min(i,vr),min(j,vc))
        end if
        if(raw_vector)then
          right=raw(min(j,rc),1)
        else
          right=raw(min(i,rr),min(j,rc))
        end if
        combined(i,j)=ieee_difference(left,-right)
      end do
    end do
    call move_alloc(combined,value);vector=.false.
  end subroutine
  function classifier_decision(self,x)result(value)
    class(bagging_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::value(:,:),raw(:,:)
    logical::vector
    integer::b
    call query(self,x)
    call require(base_decision(self%estimators_(1)%estimator),'bagging base has no decision_function')
    do b=1,min(self%n_estimators,size(self%estimators_))
      raw=decisions(self%estimators_(b)%estimator,x(:,self%estimators_features_(b)%values))
      call combine_decisions(value,vector,raw,self%estimators_(b)%estimator)
    end do
    value=value/self%n_estimators
  end function
  function classifier_decision_csr(self,x)result(value)
    class(bagging_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:,:),raw(:,:)
    logical::vector
    integer::b
    call query_csr(self,x)
    call require(base_decision(self%estimators_(1)%estimator),'bagging base has no decision_function')
    do b=1,min(self%n_estimators,size(self%estimators_))
      raw=sparse_decisions(self%estimators_(b)%estimator,csr_columns(x,self%estimators_features_(b)%values))
      call combine_decisions(value,vector,raw,self%estimators_(b)%estimator)
    end do
    value=value/self%n_estimators
  end function
  logical function consumes_weights(model) result(value)
    class(*), intent(in) :: model
    value=base_weighted(model)
    select type(model)
    class is(elastic_net)
      value=.true.
    type is(perceptron)
      value=.true.
    type is(linear_regression)
      value=.true.
    type is(ridge)
      value=.true.
    end select
  end function

  subroutine fit_weighted_regression(model,x,y,w)
    class(*), intent(inout) :: model
    real(dp), intent(in) :: x(:,:),y(:),w(:)
    select type(model)
    type is(huber_regressor)
      call fit_huber_column_subset(model,x,y,w)
    type is(linear_regression)
      call weighted_linear(model,x,y,w,0._dp)
    type is(ridge)
      call weighted_linear(model,x,y,w,model%alpha)
    class is(elastic_net)
      call model%fit(x,y,w)
    class default
      call train_regressor(model,x,y,w)
    end select
  end subroutine

  subroutine controls(self,n,p,m,nf,old,random_state)
    type(legacy_random_state),optional,intent(in)::random_state
    class(bagging_storage), intent(in) :: self
    integer, intent(in) :: n,p
    integer, intent(out) :: m,nf,old
    call require(self%n_estimators>0,'bagging n_estimators must be positive')
    if(.not.present(random_state))call require(self%random_state>=0,'bagging random_state must be nonnegative')
    call require(self%max_samples>=0.and.self%max_features>=0,'bagging sampling counts must be nonnegative')
    call require(ieee_is_finite(self%max_samples_fraction).and.ieee_is_finite(self%max_features_fraction), &
      'bagging sampling fractions must be finite')
    call require(self%max_samples_fraction>=0.and.self%max_samples_fraction<=1.and. &
      self%max_features_fraction>=0.and.self%max_features_fraction<=1,'bagging sampling fractions must be in [0,1]')
    call require(.not.(self%max_samples>0.and.self%max_samples_fraction>0).and. &
      .not.(self%max_features>0.and.self%max_features_fraction>0),'bagging sampling count/fraction conflict')
    m=n; nf=p
    if(self%max_samples>0) m=self%max_samples
    if(self%max_samples_fraction>0) m=int(self%max_samples_fraction*n)
    if(self%max_features>0) nf=self%max_features
    if(self%max_features_fraction>0) nf=max(1,int(self%max_features_fraction*p))
    call require(m<=n.and.nf<=p,'bagging sampling counts exceed population')
    call require(self%bootstrap.or..not.self%oob_score,'bagging OOB scoring requires bootstrap')
    call require(.not.(self%warm_start.and.self%oob_score),'bagging OOB scoring forbids warm_start')
    old=0
    if(self%warm_start.and.allocated(self%estimators_)) then
      old=size(self%estimators_)
      call require(self%n_estimators>=old,'bagging warm_start cannot reduce n_estimators')
      call require(p==self%n_features_in_,'bagging warm_start feature count mismatch')
    end if
  end subroutine

  subroutine fit_members(self,x,yr,yc,estimator,sample_weight,sparse_design,yr_matrix,random_state)
    class(bagging_storage), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),yr(:)
    integer, intent(in) :: yc(:)
    class(*), intent(in), optional :: estimator
    real(dp), intent(in), optional :: sample_weight(:)
    type(csr_matrix),optional,intent(in)::sparse_design
    real(dp),optional,intent(in)::yr_matrix(:,:)
    type(csr_matrix)::csr_design
    type(decision_tree_classifier) :: default_c
    type(decision_tree_regressor) :: default_r
    type(bagging_member), allocatable :: members(:)
    type(index_vector), allocatable :: features(:),samples(:)
    integer, allocatable :: seeds(:)
    real(dp), allocatable :: w(:),current(:),design(:,:)
    class(*),allocatable::configured_estimator
    type(legacy_random_state),optional,target,intent(inout)::random_state
    type(legacy_random_state),target::local_rng
    type(legacy_random_state),pointer::rng
    type(legacy_random_state)::draw_rng
    integer :: n,p,m,nf,old,b,i,seed
    logical :: classifier,weighted
    n=max(size(yr),size(yc));p=size(x,2);classifier=size(yc)>0
    call controls(self,n,p,m,nf,old,random_state)
    if(present(estimator))then
      ! The legacy explicit base is a per-fit override, not a constructor edit.
      ! Copy before replacing ESTIMATOR_, which an actual argument may reference.
      allocate(configured_estimator,source=estimator)
    end if
    if(allocated(self%estimator_)) deallocate(self%estimator_)
    if(allocated(configured_estimator))then
      allocate(self%estimator_,source=configured_estimator)
      call reset_bagging_base(self%estimator_)
    else if(allocated(self%estimator)) then
      allocate(self%estimator_,source=self%estimator)
      call reset_bagging_base(self%estimator_)
    else if(classifier) then
      allocate(self%estimator_,source=default_c)
    else
      allocate(self%estimator_,source=default_r)
    end if
    call require(base_supported(self%estimator_,classifier),'unsupported native bagging base')
    if(present(yr_matrix))call require(bagging_joint_supported(self%estimator_),'Bagging base has no joint multi-target fit')
    if(present(sparse_design))call require(sparse_leaf_supported(self%estimator_,classifier),'bagging base has no native CSR fit bridge')
    weighted=consumes_weights(self%estimator_)
    allocate(w(n),current(n)); w=1
    if(present(sample_weight))then
      call require(size(sample_weight)==n,'bagging sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'bagging sample weights must be finite')
      w=sample_weight
    end if
    allocate(members(self%n_estimators),features(self%n_estimators),samples(self%n_estimators),seeds(self%n_estimators))
    if(old>0) then
      members(:old)=self%estimators_; features(:old)=self%estimators_features_
      samples(:old)=self%estimators_samples_; seeds(:old)=self%seeds_
    end if
    if(present(random_state))then
      rng=>random_state
    else
      call local_rng%seed(self%random_state);rng=>local_rng
    end if
    if(self%n_estimators>old)then
      do b=1,old
        seed=rng%integer_index(2147483647)-1
      end do
      do b=old+1,self%n_estimators
        seeds(b)=rng%integer_index(2147483647)-1
      end do
    end if
    if(present(sample_weight).and.self%n_estimators>old)then
      call require(weighted,'bagging base has no native weighted fit')
    end if
    do b=old+1,self%n_estimators
      seed=seeds(b)
      allocate(members(b)%estimator,source=self%estimator_)
      call reset_bagging_base(members(b)%estimator)
      call seed_base(members(b)%estimator,seed)
      call draw_rng%seed(seed)
      features(b)%values=sample_indices(draw_rng,p,nf,self%bootstrap_features)
      samples(b)%values=sample_indices(draw_rng,n,m,self%bootstrap)
      if(weighted) then
        current=0
        if(self%bootstrap) then
          do i=1,m
            current(samples(b)%values(i))=current(samples(b)%values(i))+1
          end do
          do i=1,n
            current(i)=ieee_product(current(i),w(i))
          end do
        else
          current(samples(b)%values)=w(samples(b)%values)
        end if
        call require(all(ieee_is_finite(current)),'bagging bootstrap weight overflow')
        if(present(sparse_design))then
          if(nf==p.and..not.self%bootstrap_features)then
            csr_design=sparse_design
          else
            csr_design=csr_columns(sparse_design,features(b)%values)
          end if
          if(classifier)then
            call sparse_train_classifier(members(b)%estimator,csr_design,yc,current)
          else if(present(yr_matrix))then
            call bagging_joint_fit(members(b)%estimator,csr_design,yr_matrix,current)
          else
            call sparse_train_regressor(members(b)%estimator,csr_design,yr,current)
          end if
        else
          design=x(:,features(b)%values)
          if(classifier)then
            call train_classifier(members(b)%estimator,design,yc,current)
          else if(present(yr_matrix))then
            call bagging_joint_fit(members(b)%estimator,design,yr_matrix,current)
          else
            call fit_weighted_regression(members(b)%estimator,design,yr,current)
          end if
        end if
      else
        if(present(sparse_design))then
          csr_design=sparse_rows(sparse_design,samples(b)%values)
          if(nf/=p.or.self%bootstrap_features)csr_design=csr_columns(csr_design,features(b)%values)
          if(classifier)then
            call sparse_train_classifier(members(b)%estimator,csr_design,yc(samples(b)%values))
          else if(present(yr_matrix))then
            call bagging_joint_fit(members(b)%estimator,csr_design,yr_matrix(samples(b)%values,:))
          else
            call sparse_train_regressor(members(b)%estimator,csr_design,yr(samples(b)%values))
          end if
        else
          design=x(samples(b)%values,features(b)%values)
          if(classifier)then
            call train_classifier(members(b)%estimator,design,yc(samples(b)%values))
          else if(present(yr_matrix))then
            call bagging_joint_fit(members(b)%estimator,design,yr_matrix(samples(b)%values,:))
          else
            call train_regressor(members(b)%estimator,design,yr(samples(b)%values))
          end if
        end if
      end if
    end do
    call move_alloc(members,self%estimators_); call move_alloc(features,self%estimators_features_)
    call move_alloc(samples,self%estimators_samples_); call move_alloc(seeds,self%seeds_)
    self%n_features_in_=p; self%n_estimators_=self%n_estimators
    self%max_samples_=m; self%max_features_=nf
  end subroutine

  subroutine classifier_fit(self,x,y,estimator,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(bagging_classifier), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    class(*), intent(in), optional :: estimator
    real(dp), intent(in), optional :: sample_weight(:)
    integer, allocatable :: encoded(:),classes(:)
    integer :: i
    call check_xy(x,size(y)); classes=unique_labels(y)
    if(self%warm_start.and.allocated(self%classes_)) then
      call require(size(classes)==size(self%classes_),'bagging warm_start class count mismatch')
      call require(all(classes==self%classes_),'bagging warm_start classes changed')
    end if
    self%classes_=classes; self%n_classes_=size(classes)
    encoded=[(label_index(classes,y(i))-1,i=1,size(y))]
    call fit_members(self,x,[real(dp)::],encoded,estimator,sample_weight,random_state=random_state)
    if(allocated(self%oob_decision_function_)) deallocate(self%oob_decision_function_)
    if(self%oob_score) call classifier_oob(self,x,encoded)
  end subroutine

  subroutine regressor_fit(self,x,y,estimator,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(bagging_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    class(*), intent(in), optional :: estimator
    real(dp), intent(in), optional :: sample_weight(:)
    call check_xy(x,size(y)); call finite_x(reshape(y,[size(y),1]))
    call fit_members(self,x,y,[integer::],estimator,sample_weight,random_state=random_state)
    self%n_outputs_=1
    if(allocated(self%oob_prediction_)) deallocate(self%oob_prediction_)
    if(self%oob_score) call regressor_oob(self,x,y)
  end subroutine

  subroutine query(self,x)
    class(bagging_storage), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    call require(allocated(self%estimators_),'bagging estimator is not fitted')
    call require(self%n_estimators>0,'bagging n_estimators must be positive')
    call require(size(x,1)>0.and.size(x,2)>0,'bagging queries must be nonempty')
    call require(size(x,2)==self%n_features_in_,'bagging query feature count mismatch')
  end subroutine

  function member_probability(model,x,k,oob) result(value)
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: k
    logical, intent(in), optional :: oob
    real(dp), allocatable :: value(:,:),raw(:,:)
    integer, allocatable :: classes(:),predicted(:)
    integer :: j,i
    allocate(value(size(x,1),k)); value=0
    if(base_proba(model)) then
      raw=probabilities(model,x); classes=base_classes(model)
      call require(size(raw,2)==size(classes),'bagging base probability shape mismatch')
      if(present(oob)) then
        if(oob) then
          ! Literal sklearn 1.6.1 OOB addition uses NumPy broadcasting.
          call require(size(raw,2)==k.or.size(raw,2)==1,'bagging OOB probability class shape mismatch')
          do j=1,k
            value(:,j)=raw(:,min(j,size(raw,2)))
          end do
          return
        end if
      end if
      call require(all(classes>=0).and.all(classes<k),'bagging base returned an invalid encoded class')
      do j=1,size(classes)
        value(:,classes(j)+1)=raw(:,j)
      end do
    else
      predicted=labels(model,x)
      call require(all(predicted>=0).and.all(predicted<k),'bagging base returned an invalid encoded class')
      do i=1,size(predicted)
        value(i,predicted(i)+1)=1
      end do
    end if
  end function

  function classifier_probability(self,x) result(value)
    class(bagging_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: value(:,:),raw(:,:)
    integer :: b,i,j
    call query(self,x); allocate(value(size(x,1),self%n_classes_)); value=0
    do b=1,min(self%n_estimators,size(self%estimators_))
      raw=member_probability(self%estimators_(b)%estimator,x(:,self%estimators_features_(b)%values),self%n_classes_)
      do j=1,size(value,2)
        do i=1,size(value,1)
          value(i,j)=ieee_difference(value(i,j),-raw(i,j))
        end do
      end do
    end do
    value=value/self%n_estimators
  end function

  function classifier_predict(self,x) result(value)
    class(bagging_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: value(:)
    real(dp), allocatable :: response(:,:)
    integer :: i
    response=self%predict_proba(x); allocate(value(size(x,1)))
    do i=1,size(value)
      value(i)=self%classes_(ieee_argmax(response(i,:)))
    end do
  end function

  function regressor_predict(self,x) result(value)
    class(bagging_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: value(:),raw(:)
    integer :: b,i
    call require(self%n_outputs_==1,'joint Bagging prediction requires predict_matrix')
    call query(self,x); allocate(value(size(x,1))); value=0
    do b=1,min(self%n_estimators,size(self%estimators_))
      raw=regression(self%estimators_(b)%estimator,x(:,self%estimators_features_(b)%values))
      do i=1,size(value)
        value(i)=ieee_difference(value(i),-raw(i))
      end do
    end do
    value=value/self%n_estimators
  end function

  subroutine classifier_oob(self,x,y)
    class(bagging_classifier), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    logical :: mask(size(y))
    integer, allocatable :: ids(:)
    real(dp), allocatable :: raw(:,:),totals(:,:)
    real(dp) :: mass
    integer :: b,i,j,correct
    allocate(totals(size(y),self%n_classes_)); totals=0
    do b=1,size(self%estimators_)
      mask=.true.; mask(self%estimators_samples_(b)%values)=.false.
      ids=pack([(i,i=1,size(y))],mask)
      if(size(ids)==0) cycle
      raw=member_probability(self%estimators_(b)%estimator,x(ids,self%estimators_features_(b)%values), &
        self%n_classes_,.true.)
      do j=1,self%n_classes_
        do i=1,size(ids)
          totals(ids(i),j)=ieee_difference(totals(ids(i),j),-raw(i,j))
        end do
      end do
    end do
    allocate(self%oob_decision_function_(size(y),self%n_classes_)); correct=0
    do i=1,size(y)
      if(ieee_argmax(totals(i,:))-1==y(i)) correct=correct+1
      mass=ieee_total(totals(i,:))
      do j=1,self%n_classes_
        self%oob_decision_function_(i,j)=ieee_quotient(totals(i,j),mass)
      end do
    end do
    self%oob_score_=real(correct,dp)/size(y)
  end subroutine

  subroutine regressor_oob(self,x,y)
    class(bagging_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    logical :: mask(size(y))
    integer, allocatable :: ids(:)
    integer :: counts(size(y)),b,i
    real(dp), allocatable :: raw(:)
    allocate(self%oob_prediction_(size(y))); self%oob_prediction_=0; counts=0
    do b=1,size(self%estimators_)
      mask=.true.; mask(self%estimators_samples_(b)%values)=.false.
      ids=pack([(i,i=1,size(y))],mask)
      if(size(ids)==0) cycle
      raw=regression(self%estimators_(b)%estimator,x(ids,self%estimators_features_(b)%values))
      do i=1,size(ids)
        self%oob_prediction_(ids(i))=ieee_difference(self%oob_prediction_(ids(i)),-raw(i))
        counts(ids(i))=counts(ids(i))+1
      end do
    end do
    self%oob_prediction_=self%oob_prediction_/max(counts,1)
    self%oob_score_=regression_score(y,self%oob_prediction_)
  end subroutine

  real(dp) function classifier_score(self,x,y,sample_weight) result(value)
    class(bagging_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    integer, allocatable :: predicted(:)
    predicted=self%predict(x)
    call require(size(y)==size(predicted),'bagging score target length mismatch')
    call score_weights(sample_weight,size(y))
    value=ieee_mean(merge(1._dp,0._dp,predicted==y),sample_weight)
  end function

  real(dp) function regressor_score(self,x,y,sample_weight) result(value)
    class(bagging_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable :: predicted(:)
    predicted=self%predict(x); value=regression_score(y,predicted,sample_weight)
  end function
  subroutine classifier_fit_csr(self,x,y,estimator,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(bagging_classifier), intent(inout) :: self
    type(csr_matrix),intent(in)::x
    integer, intent(in) :: y(:)
    class(*), intent(in), optional :: estimator
    real(dp), intent(in), optional :: sample_weight(:)
    integer, allocatable :: encoded(:),classes(:)
    integer :: i
    real(dp),allocatable::dummy(:,:)
    call check_csr(x,size(y));allocate(dummy(0,x%n_cols)); classes=unique_labels(y)
    if(self%warm_start.and.allocated(self%classes_)) then
      call require(size(classes)==size(self%classes_),'bagging warm_start class count mismatch')
      call require(all(classes==self%classes_),'bagging warm_start classes changed')
    end if
    self%classes_=classes; self%n_classes_=size(classes)
    encoded=[(label_index(classes,y(i))-1,i=1,size(y))]
    call fit_members(self,dummy,[real(dp)::],encoded,estimator,sample_weight,x,random_state=random_state)
    if(allocated(self%oob_decision_function_)) deallocate(self%oob_decision_function_)
    if(self%oob_score) call classifier_oob_csr(self,x,encoded)
  end subroutine
  subroutine classifier_fit_csc(self,x,y,estimator,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(bagging_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    call x%validate()
    call classifier_fit_csr(self,csr_from_csc(x),y,estimator,sample_weight,random_state=random_state)
  end subroutine
  subroutine regressor_fit_csr(self,x,y,estimator,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(bagging_regressor), intent(inout) :: self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*), intent(in), optional :: estimator
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp),allocatable::dummy(:,:)
    call check_csr(x,size(y));allocate(dummy(0,x%n_cols)); call finite_x(reshape(y,[size(y),1]))
    call fit_members(self,dummy,y,[integer::],estimator,sample_weight,x,random_state=random_state)
    self%n_outputs_=1
    if(allocated(self%oob_prediction_)) deallocate(self%oob_prediction_)
    if(self%oob_score) call regressor_oob_csr(self,x,y)
  end subroutine
  subroutine regressor_fit_csc(self,x,y,estimator,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(bagging_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    call x%validate()
    call regressor_fit_csr(self,csr_from_csc(x),y,estimator,sample_weight,random_state=random_state)
  end subroutine
  subroutine query_csr(self,x)
    class(bagging_storage), intent(in) :: self
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(allocated(self%estimators_),'bagging estimator is not fitted')
    call require(self%n_estimators>0,'bagging n_estimators must be positive')
    call require(x%n_rows>0.and.x%n_cols>0,'bagging queries must be nonempty')
    call require(x%n_cols==self%n_features_in_,'bagging query feature count mismatch')
  end subroutine
  function member_probability_csr(model,x,k,oob) result(value)
    class(*), intent(in) :: model
    type(csr_matrix),intent(in)::x
    integer, intent(in) :: k
    logical, intent(in), optional :: oob
    real(dp), allocatable :: value(:,:),raw(:,:)
    integer, allocatable :: classes(:),predicted(:)
    integer :: j,i
    allocate(value(x%n_rows,k)); value=0
    if(base_proba(model)) then
      raw=sparse_probabilities(model,x); classes=base_classes(model)
      call require(size(raw,2)==size(classes),'bagging base probability shape mismatch')
      if(present(oob)) then
        if(oob) then
          ! Literal sklearn 1.6.1 OOB addition uses NumPy broadcasting.
          call require(size(raw,2)==k.or.size(raw,2)==1,'bagging OOB probability class shape mismatch')
          do j=1,k
            value(:,j)=raw(:,min(j,size(raw,2)))
          end do
          return
        end if
      end if
      call require(all(classes>=0).and.all(classes<k),'bagging base returned an invalid encoded class')
      do j=1,size(classes)
        value(:,classes(j)+1)=raw(:,j)
      end do
    else
      predicted=sparse_labels(model,x)
      call require(all(predicted>=0).and.all(predicted<k),'bagging base returned an invalid encoded class')
      do i=1,size(predicted)
        value(i,predicted(i)+1)=1
      end do
    end if
  end function
  function classifier_probability_csr(self,x) result(value)
    class(bagging_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    real(dp), allocatable :: value(:,:),raw(:,:)
    integer :: b,i,j
    call query_csr(self,x); allocate(value(x%n_rows,self%n_classes_)); value=0
    do b=1,min(self%n_estimators,size(self%estimators_))
      raw=member_probability_csr(self%estimators_(b)%estimator,csr_columns(x,self%estimators_features_(b)%values),self%n_classes_)
      do j=1,size(value,2)
        do i=1,size(value,1)
          value(i,j)=ieee_difference(value(i,j),-raw(i,j))
        end do
      end do
    end do
    value=value/self%n_estimators
  end function
  function classifier_predict_csr(self,x) result(value)
    class(bagging_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    integer, allocatable :: value(:)
    real(dp), allocatable :: response(:,:)
    integer :: i
    response=self%predict_proba(x); allocate(value(x%n_rows))
    do i=1,size(value)
      value(i)=self%classes_(ieee_argmax(response(i,:)))
    end do
  end function
  function regressor_predict_csr(self,x) result(value)
    class(bagging_regressor), intent(in) :: self
    type(csr_matrix),intent(in)::x
    real(dp), allocatable :: value(:),raw(:)
    integer :: b,i
    call require(self%n_outputs_==1,'joint Bagging prediction requires predict_matrix')
    call query_csr(self,x); allocate(value(x%n_rows)); value=0
    do b=1,min(self%n_estimators,size(self%estimators_))
      raw=sparse_regression(self%estimators_(b)%estimator,csr_columns(x,self%estimators_features_(b)%values))
      do i=1,size(value)
        value(i)=ieee_difference(value(i),-raw(i))
      end do
    end do
    value=value/self%n_estimators
  end function
  subroutine classifier_oob_csr(self,x,y)
    class(bagging_classifier), intent(inout) :: self
    type(csr_matrix),intent(in)::x
    integer, intent(in) :: y(:)
    logical :: mask(size(y))
    integer, allocatable :: ids(:)
    real(dp), allocatable :: raw(:,:),totals(:,:)
    real(dp) :: mass
    integer :: b,i,j,correct
    allocate(totals(size(y),self%n_classes_)); totals=0
    do b=1,size(self%estimators_)
      mask=.true.; mask(self%estimators_samples_(b)%values)=.false.
      ids=pack([(i,i=1,size(y))],mask)
      if(size(ids)==0) cycle
      raw=member_probability_csr(self%estimators_(b)%estimator,csr_columns(sparse_rows(x,ids),self%estimators_features_(b)%values), &
        self%n_classes_,.true.)
      do j=1,self%n_classes_
        do i=1,size(ids)
          totals(ids(i),j)=ieee_difference(totals(ids(i),j),-raw(i,j))
        end do
      end do
    end do
    allocate(self%oob_decision_function_(size(y),self%n_classes_)); correct=0
    do i=1,size(y)
      if(ieee_argmax(totals(i,:))-1==y(i)) correct=correct+1
      mass=ieee_total(totals(i,:))
      do j=1,self%n_classes_
        self%oob_decision_function_(i,j)=ieee_quotient(totals(i,j),mass)
      end do
    end do
    self%oob_score_=real(correct,dp)/size(y)
  end subroutine
  subroutine regressor_oob_csr(self,x,y)
    class(bagging_regressor), intent(inout) :: self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    logical :: mask(size(y))
    integer, allocatable :: ids(:)
    integer :: counts(size(y)),b,i
    real(dp), allocatable :: raw(:)
    allocate(self%oob_prediction_(size(y))); self%oob_prediction_=0; counts=0
    do b=1,size(self%estimators_)
      mask=.true.; mask(self%estimators_samples_(b)%values)=.false.
      ids=pack([(i,i=1,size(y))],mask)
      if(size(ids)==0) cycle
      raw=sparse_regression(self%estimators_(b)%estimator,csr_columns(sparse_rows(x,ids),self%estimators_features_(b)%values))
      do i=1,size(ids)
        self%oob_prediction_(ids(i))=ieee_difference(self%oob_prediction_(ids(i)),-raw(i))
        counts(ids(i))=counts(ids(i))+1
      end do
    end do
    self%oob_prediction_=self%oob_prediction_/max(counts,1)
    self%oob_score_=regression_score(y,self%oob_prediction_)
  end subroutine
  real(dp) function classifier_score_csr(self,x,y,sample_weight) result(value)
    class(bagging_classifier), intent(in) :: self
    type(csr_matrix),intent(in)::x
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    integer, allocatable :: predicted(:)
    predicted=self%predict(x)
    call require(size(y)==size(predicted),'bagging score target length mismatch')
    call score_weights(sample_weight,size(y))
    value=ieee_mean(merge(1._dp,0._dp,predicted==y),sample_weight)
  end function
  real(dp) function regressor_score_csr(self,x,y,sample_weight) result(value)
    class(bagging_regressor), intent(in) :: self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable :: predicted(:)
    predicted=self%predict(x); value=regression_score(y,predicted,sample_weight)
  end function
  subroutine check_csr(x,n)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::n
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'X must be nonempty')
    call require(x%n_rows==n,'X and y sample counts differ')
  end subroutine
  subroutine regressor_matrix_fit(self,x,y,estimator,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(bagging_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    call check_xy(x,size(y,1));call finite_x(y)
    call require(size(y,2)>0,'Bagging matrix fit needs a target')
    if(size(y,2)==1)then
      call regressor_fit(self,x,y(:,1),estimator,sample_weight,random_state=random_state);return
    end if
    call fit_members(self,x,y(:,1),[integer::],estimator,sample_weight,yr_matrix=y,random_state=random_state)
    self%n_outputs_=size(y,2)
    if(allocated(self%oob_prediction_))deallocate(self%oob_prediction_)
    call require(.not.self%oob_score,'sklearn 1.6.1 joint Bagging OOB prediction has incompatible broadcasting')
  end subroutine
  subroutine regressor_matrix_fit_csr(self,x,y,estimator,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(bagging_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::dummy(:,:)
    call check_csr(x,size(y,1));call finite_x(y)
    call require(size(y,2)>0,'Bagging matrix fit needs a target')
    if(size(y,2)==1)then
      call regressor_fit_csr(self,x,y(:,1),estimator,sample_weight,random_state=random_state);return
    end if
    allocate(dummy(0,x%n_cols))
    call fit_members(self,dummy,y(:,1),[integer::],estimator,sample_weight,x,y,random_state=random_state)
    self%n_outputs_=size(y,2)
    if(allocated(self%oob_prediction_))deallocate(self%oob_prediction_)
    call require(.not.self%oob_score,'sklearn 1.6.1 joint Bagging OOB prediction has incompatible broadcasting')
  end subroutine
  subroutine regressor_matrix_fit_csc(self,x,y,estimator,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(bagging_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    class(*),optional,intent(in)::estimator
    real(dp),optional,intent(in)::sample_weight(:)
    call x%validate();call regressor_matrix_fit_csr(self,csr_from_csc(x),y,estimator,sample_weight,random_state=random_state)
  end subroutine
  function regressor_matrix_predict(self,x)result(value)
    class(bagging_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::value(:,:),raw(:,:)
    logical::vector
    integer::b
    call query(self,x)
    do b=1,min(self%n_estimators,size(self%estimators_))
      raw=bagging_joint_predict(self%estimators_(b)%estimator,x(:,self%estimators_features_(b)%values))
      call combine_decisions(value,vector,raw,self%estimators_(b)%estimator)
    end do
    value=value/self%n_estimators
  end function
  function regressor_matrix_predict_csr(self,x)result(value)
    class(bagging_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:,:),raw(:,:)
    logical::vector
    integer::b
    call query_csr(self,x)
    do b=1,min(self%n_estimators,size(self%estimators_))
      raw=bagging_joint_predict(self%estimators_(b)%estimator,csr_columns(x,self%estimators_features_(b)%values))
      call combine_decisions(value,vector,raw,self%estimators_(b)%estimator)
    end do
    value=value/self%n_estimators
  end function
  real(dp)function regressor_matrix_score(self,x,y,sample_weight)result(value)
    class(bagging_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function
  real(dp)function regressor_matrix_score_csr(self,x,y,sample_weight)result(value)
    class(bagging_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict_matrix(x),sample_weight=sample_weight)
  end function

end module
