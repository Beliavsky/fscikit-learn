! Missing-feature forest validation follows sklearn ensemble/_forest.py and
! tree/_classes.py (retained BSD-3-Clause); typed native integration is MIT.
module sklearn_forest_core
  use sklearn_tree_features,only:feature_count_control,sample_count_control
  use sklearn_csc,only:csc_matrix,csc_from_csr,csr_from_csc
  use sklearn_libsvm_sparse,only:sparse_rows
  use sklearn_sparse, only: csr_matrix
  use sklearn_class_weight, only: class_weight_map,compute_sample_weight
  use sklearn_label_binarization,only:label_set
  use sklearn_legacy_rng, only: legacy_random_state
  use sklearn_ieee_math, only: ieee_difference,ieee_product,ieee_quotient,ieee_total,ieee_mean,ieee_argmax
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_negative_inf
  use, intrinsic :: iso_fortran_env, only: real32,int64
  use sklearn_common
  use sklearn_tree
  use sklearn_metrics, only: accuracy_score,r2_score
  implicit none
  private
  public :: random_forest_classifier,random_forest_regressor,extra_trees_classifier,extra_trees_regressor
  public :: clone_forest_regression
  public :: reset_forest_fit
  ! sklearn 1.6.1 ensemble/_forest.py: shared weighted component trees.
  type :: random_forest_classifier
    integer,allocatable::monotonic_cst(:)
    integer :: n_estimators=100,max_depth=unlimited_tree_depth,min_samples_leaf=1,min_samples_split=2
    integer :: max_features=0,random_state=0
    integer :: max_leaf_nodes=0
    integer :: max_samples=0,n_features_in_=0,n_classes_=0,n_outputs_=1
    integer,private::n_samples_fit_=0,n_samples_bootstrap_=0
    type(feature_count_control),private::feature_control_
    type(sample_count_control),private::leaf_control_,split_control_
    real(dp),private::max_samples_fraction_=0
    logical,private::fractional_samples_=.false.
    integer,allocatable::n_classes_multi_(:)
    type(label_set),allocatable::classes_multi_(:)
    character(16) :: criterion='gini'
    character(20) :: class_weight='none'
    type(class_weight_map), allocatable :: class_weight_values
    type(class_weight_map),allocatable::class_weight_values_multi(:)
    real(dp) :: min_impurity_decrease=0,ccp_alpha=0,min_weight_fraction_leaf=0
    logical :: bootstrap=.true.,random_thresholds=.false.,warm_start=.false.
    logical::oob_score=.false.
    logical,private::bootstrap_set_=.false.
    real(dp)::oob_score_=0
    real(dp),allocatable::oob_decision_function_(:,:)
    type(tree_probability),allocatable::oob_decision_function_multi_(:)
    integer,allocatable::oob_counts_(:)
    integer, allocatable :: classes_(:)
    type(decision_tree_classifier), allocatable :: estimators_(:)
    real(dp), allocatable :: feature_importances_(:)
  contains
    procedure,private::leaf_integer=>forest_classifier_leaf_integer,leaf_real=>forest_classifier_leaf_real
    procedure,private::split_integer=>forest_classifier_split_integer,split_real=>forest_classifier_split_real
    generic::set_min_samples_leaf=>leaf_integer,leaf_real
    generic::set_min_samples_split=>split_integer,split_real
    procedure,private::fit_single=>forest_classifier_fit,fit_multi=>forest_classifier_fit_multi
    procedure,private :: fit_csr_single=>forest_classifier_fit_csr_single
    procedure,private :: fit_csr_multi=>forest_classifier_fit_csr_multi
    procedure,private :: fit_csc_single=>forest_classifier_fit_csc_single
    procedure,private :: fit_csc_multi=>forest_classifier_fit_csc_multi
    generic::fit=>fit_single,fit_multi,fit_csr_single,fit_csr_multi,fit_csc_single,fit_csc_multi
    procedure,private :: decision_path_dense=>forest_classifier_path,decision_path_sparse=>forest_classifier_path_csr
    generic :: decision_path=>decision_path_dense,decision_path_sparse
    procedure,private :: apply_dense=>forest_classifier_apply,apply_sparse=>forest_classifier_apply_csr
    generic :: apply=>apply_dense,apply_sparse
    procedure,private :: predict_log_proba_dense=>forest_log_proba,predict_log_proba_sparse=>forest_log_proba_csr
    generic :: predict_log_proba=>predict_log_proba_dense,predict_log_proba_sparse
    procedure,private :: predict_proba_dense=>forest_proba,predict_proba_sparse=>forest_proba_csr
    generic :: predict_proba=>predict_proba_dense,predict_proba_sparse
    procedure,private :: predict_dense=>forest_classifier_predict,predict_sparse=>forest_classifier_predict_csr
    generic :: predict=>predict_dense,predict_sparse
    procedure,private::score_single=>forest_classifier_score,score_multi=>forest_classifier_score_multi
    procedure,private :: score_sparse=>forest_classifier_score_csr,score_sparse_multi=>forest_classifier_score_multi_csr
    generic :: score=>score_single,score_multi,score_sparse,score_sparse_multi
    procedure,private :: predict_multi_dense=>forest_classifier_predict_multi,predict_multi_sparse=>forest_classifier_predict_multi_csr
    generic :: predict_multi=>predict_multi_dense,predict_multi_sparse
    procedure,private :: predict_proba_multi_dense=>forest_proba_multi,predict_proba_multi_sparse=>forest_proba_multi_csr
    generic :: predict_proba_multi=>predict_proba_multi_dense,predict_proba_multi_sparse
    procedure,private :: predict_log_proba_multi_dense=>forest_log_proba_multi,predict_log_proba_multi_sparse=>forest_log_proba_multi_csr
    generic :: predict_log_proba_multi=>predict_log_proba_multi_dense,predict_log_proba_multi_sparse
    procedure::set_bootstrap=>forest_classifier_set_bootstrap,estimators_samples=>forest_classifier_samples
    procedure,private::samples_integer=>classifier_samples_integer,samples_real=>classifier_samples_real
    generic::set_max_samples=>samples_integer,samples_real
    procedure,private::features_integer=>classifier_features_integer,features_real=>classifier_features_real
    procedure,private::features_name=>classifier_features_name
    generic::set_max_features=>features_integer,features_real,features_name

  end type
  type, extends(random_forest_classifier) :: extra_trees_classifier
  contains
    procedure,private::fit_single=>extra_classifier_fit,fit_multi=>extra_classifier_fit_multi
  end type
  type :: random_forest_regressor
    integer,allocatable::monotonic_cst(:)
    integer :: n_estimators=100,max_depth=unlimited_tree_depth,min_samples_leaf=1,min_samples_split=2
    integer :: max_features=0,random_state=0
    integer :: max_leaf_nodes=0
    integer :: max_samples=0,n_features_in_=0,n_outputs_=1
    integer,private::n_samples_fit_=0,n_samples_bootstrap_=0
    type(feature_count_control),private::feature_control_
    type(sample_count_control),private::leaf_control_,split_control_
    real(dp),private::max_samples_fraction_=0
    logical,private::fractional_samples_=.false.
    character(16) :: criterion='squared_error'
    real(dp) :: min_impurity_decrease=0,ccp_alpha=0,min_weight_fraction_leaf=0
    logical :: bootstrap=.true.,random_thresholds=.false.,warm_start=.false.
    logical :: oob_score=.false.
    logical,private::bootstrap_set_=.false.
    real(dp)::oob_score_=0
    real(dp),allocatable::oob_prediction_(:),oob_prediction_multi_(:,:)
    integer,allocatable::oob_counts_(:)
    type(decision_tree_regressor), allocatable :: estimators_(:)
    real(dp), allocatable :: feature_importances_(:)
  contains
    procedure,private::rng_dv=>forest_fit_rng_dv,rng_dm=>forest_fit_rng_dm
    procedure,private::rng_sv=>forest_fit_rng_sv,rng_sm=>forest_fit_rng_sm
    procedure,private::rng_cv=>forest_fit_rng_cv,rng_cm=>forest_fit_rng_cm
    generic::fit_with_rng=>rng_dv,rng_dm,rng_sv,rng_sm,rng_cv,rng_cm
    procedure,private::leaf_integer=>forest_regressor_leaf_integer,leaf_real=>forest_regressor_leaf_real
    procedure,private::split_integer=>forest_regressor_split_integer,split_real=>forest_regressor_split_real
    generic::set_min_samples_leaf=>leaf_integer,leaf_real
    generic::set_min_samples_split=>split_integer,split_real
    procedure,private::fit_single=>forest_regressor_fit,fit_multi=>forest_regressor_fit_multi
    procedure,private :: fit_csr_single=>forest_regressor_fit_csr_single
    procedure,private :: fit_csr_multi=>forest_regressor_fit_csr_multi
    procedure,private :: fit_csc_single=>forest_regressor_fit_csc_single
    procedure,private :: fit_csc_multi=>forest_regressor_fit_csc_multi
    generic::fit=>fit_single,fit_multi,fit_csr_single,fit_csr_multi,fit_csc_single,fit_csc_multi
    procedure,private :: decision_path_dense=>forest_regressor_path,decision_path_sparse=>forest_regressor_path_csr
    generic :: decision_path=>decision_path_dense,decision_path_sparse
    procedure,private :: apply_dense=>forest_regressor_apply,apply_sparse=>forest_regressor_apply_csr
    generic :: apply=>apply_dense,apply_sparse
    procedure,private :: predict_dense=>forest_regressor_predict,predict_sparse=>forest_regressor_predict_csr
    generic :: predict=>predict_dense,predict_sparse
    procedure,private :: predict_multi_dense=>forest_regressor_predict_multi,predict_multi_sparse=>forest_regressor_predict_multi_csr
    generic :: predict_multi=>predict_multi_dense,predict_multi_sparse
    procedure,private::score_single=>forest_regressor_score,score_multi=>forest_regressor_score_multi
    procedure,private :: score_sparse=>forest_regressor_score_csr,score_sparse_multi=>forest_regressor_score_multi_csr
    generic :: score=>score_single,score_multi,score_sparse,score_sparse_multi
    procedure::set_bootstrap=>forest_regressor_set_bootstrap
    procedure::estimators_samples=>forest_regressor_samples
    procedure,private::samples_integer=>regressor_samples_integer,samples_real=>regressor_samples_real
    generic::set_max_samples=>samples_integer,samples_real
    procedure,private::features_integer=>regressor_features_integer,features_real=>regressor_features_real
    procedure,private::features_name=>regressor_features_name
    generic::set_max_features=>features_integer,features_real,features_name

  end type
  type, extends(random_forest_regressor) :: extra_trees_regressor
  contains
    procedure,private::fit_single=>extra_regressor_fit,fit_multi=>extra_regressor_fit_multi
  end type
contains
  subroutine clone_forest_regression(prototype,model)
    class(random_forest_regressor),intent(in)::prototype
    class(*),allocatable,intent(out)::model
    select type(prototype)
    type is(extra_trees_regressor);allocate(model,source=extra_trees_regressor())
    type is(random_forest_regressor);allocate(model,source=random_forest_regressor())
    class default;call require(.false.,'unsupported forest regression clone type')
    end select
    select type(target=>model)
    class is(random_forest_regressor)
      target%n_estimators=prototype%n_estimators;target%max_depth=prototype%max_depth
      target%min_samples_leaf=prototype%min_samples_leaf;target%min_samples_split=prototype%min_samples_split
      target%max_features=prototype%max_features;target%random_state=prototype%random_state
      target%max_leaf_nodes=prototype%max_leaf_nodes;target%max_samples=prototype%max_samples
      target%criterion=prototype%criterion;target%min_impurity_decrease=prototype%min_impurity_decrease
      target%ccp_alpha=prototype%ccp_alpha;target%min_weight_fraction_leaf=prototype%min_weight_fraction_leaf
      target%bootstrap=prototype%bootstrap;target%bootstrap_set_=prototype%bootstrap_set_
      target%random_thresholds=prototype%random_thresholds;target%warm_start=prototype%warm_start
      target%oob_score=prototype%oob_score;target%feature_control_=prototype%feature_control_
      target%leaf_control_=prototype%leaf_control_;target%split_control_=prototype%split_control_
      target%max_samples_fraction_=prototype%max_samples_fraction_;target%fractional_samples_=prototype%fractional_samples_
      if(allocated(prototype%monotonic_cst))target%monotonic_cst=prototype%monotonic_cst
    end select
  end subroutine
  subroutine forest_regressor_leaf_integer(self,value)
    class(random_forest_regressor),intent(inout)::self
    integer,intent(in)::value
    self%min_samples_leaf=value;call self%leaf_control_%reset()
  end subroutine
  subroutine forest_regressor_leaf_real(self,value)
    class(random_forest_regressor),intent(inout)::self
    real(dp),intent(in)::value
    self%min_samples_leaf=0;call self%leaf_control_%set(value)
  end subroutine
  subroutine forest_regressor_split_integer(self,value)
    class(random_forest_regressor),intent(inout)::self
    integer,intent(in)::value
    self%min_samples_split=value;call self%split_control_%reset()
  end subroutine
  subroutine forest_regressor_split_real(self,value)
    class(random_forest_regressor),intent(inout)::self
    real(dp),intent(in)::value
    self%min_samples_split=0;call self%split_control_%set(value)
  end subroutine
  subroutine forest_classifier_leaf_integer(self,value)
    class(random_forest_classifier),intent(inout)::self
    integer,intent(in)::value
    self%min_samples_leaf=value;call self%leaf_control_%reset()
  end subroutine
  subroutine forest_classifier_leaf_real(self,value)
    class(random_forest_classifier),intent(inout)::self
    real(dp),intent(in)::value
    self%min_samples_leaf=0;call self%leaf_control_%set(value)
  end subroutine
  subroutine forest_classifier_split_integer(self,value)
    class(random_forest_classifier),intent(inout)::self
    integer,intent(in)::value
    self%min_samples_split=value;call self%split_control_%reset()
  end subroutine
  subroutine forest_classifier_split_real(self,value)
    class(random_forest_classifier),intent(inout)::self
    real(dp),intent(in)::value
    self%min_samples_split=0;call self%split_control_%set(value)
  end subroutine
  subroutine classifier_features_integer(self,value)
    class(random_forest_classifier),intent(inout)::self
    integer,intent(in)::value
    self%max_features=value;call self%feature_control_%reset()
  end subroutine
  subroutine classifier_features_real(self,value)
    class(random_forest_classifier),intent(inout)::self
    real(dp),intent(in)::value
    self%max_features=0;call self%feature_control_%set(value)
  end subroutine
  subroutine classifier_features_name(self,value)
    class(random_forest_classifier),intent(inout)::self
    character(*),intent(in)::value
    self%max_features=0;call self%feature_control_%set(value)
  end subroutine
  subroutine regressor_features_integer(self,value)
    class(random_forest_regressor),intent(inout)::self
    integer,intent(in)::value
    self%max_features=value;call self%feature_control_%reset()
  end subroutine
  subroutine regressor_features_real(self,value)
    class(random_forest_regressor),intent(inout)::self
    real(dp),intent(in)::value
    self%max_features=0;call self%feature_control_%set(value)
  end subroutine
  subroutine regressor_features_name(self,value)
    class(random_forest_regressor),intent(inout)::self
    character(*),intent(in)::value
    self%max_features=0;call self%feature_control_%set(value)
  end subroutine
  subroutine classifier_samples_integer(self,value)
    class(random_forest_classifier),intent(inout)::self
    integer,intent(in)::value
    self%max_samples=value;self%fractional_samples_=.false.
  end subroutine
  subroutine classifier_samples_real(self,value)
    class(random_forest_classifier),intent(inout)::self
    real(dp),intent(in)::value
    self%max_samples=0;self%fractional_samples_=.true.;self%max_samples_fraction_=value
  end subroutine
  subroutine regressor_samples_integer(self,value)
    class(random_forest_regressor),intent(inout)::self
    integer,intent(in)::value
    self%max_samples=value;self%fractional_samples_=.false.
  end subroutine
  subroutine regressor_samples_real(self,value)
    class(random_forest_regressor),intent(inout)::self
    real(dp),intent(in)::value
    self%max_samples=0;self%fractional_samples_=.true.;self%max_samples_fraction_=value
  end subroutine
  ! sklearn ensemble/_forest.py: Python round uses nearest, ties to even.
  integer function forest_sample_count(n,count,fractional,fraction,bootstrap) result(ns)
    integer,intent(in)::n,count
    logical,intent(in)::fractional,bootstrap
    real(dp),intent(in)::fraction
    real(dp)::draws,remainder
    call require(count>=0.and.count<=n,'invalid forest max_samples')
    call require(bootstrap.or.(count==0.and..not.fractional),'forest max_samples requires bootstrap')
    ns=n
    if(fractional.and.count==0)then
      call require(ieee_is_finite(fraction),'forest max_samples fraction must be finite')
      call require(fraction>0.and.fraction<=1,'forest max_samples fraction must be in (0,1]')
      draws=real(n,dp)*fraction;ns=floor(draws);remainder=draws-real(ns,dp)
      if(remainder>.5_dp.or.(remainder==.5_dp.and.mod(ns,2)==1))ns=ns+1
      ns=max(1,ns)
    end if
    if(count>0)ns=count
  end function
  subroutine reset_forest_fit(model)
    class(*),intent(inout)::model
    select type(model)
    class is(random_forest_classifier)
      if(allocated(model%estimators_))deallocate(model%estimators_)
      if(allocated(model%feature_importances_))deallocate(model%feature_importances_)
      if(allocated(model%classes_))deallocate(model%classes_)
      if(allocated(model%classes_multi_))deallocate(model%classes_multi_)
      if(allocated(model%n_classes_multi_))deallocate(model%n_classes_multi_)
      if(allocated(model%oob_decision_function_))deallocate(model%oob_decision_function_)
      if(allocated(model%oob_decision_function_multi_))deallocate(model%oob_decision_function_multi_)
      if(allocated(model%oob_counts_))deallocate(model%oob_counts_)
      model%n_features_in_=0;model%n_outputs_=1;model%n_classes_=0;model%oob_score_=0
      model%n_samples_fit_=0;model%n_samples_bootstrap_=0
    class is(random_forest_regressor)
      if(allocated(model%estimators_))deallocate(model%estimators_)
      if(allocated(model%feature_importances_))deallocate(model%feature_importances_)
      if(allocated(model%oob_prediction_))deallocate(model%oob_prediction_)
      if(allocated(model%oob_prediction_multi_))deallocate(model%oob_prediction_multi_)
      if(allocated(model%oob_counts_))deallocate(model%oob_counts_)
      model%n_features_in_=0;model%n_outputs_=1;model%oob_score_=0
      model%n_samples_fit_=0;model%n_samples_bootstrap_=0
    end select
  end subroutine
  subroutine check_forest_controls(depth,split,leaf,budget,features,seed,decrease,alpha,fraction,p)
    integer,intent(in)::depth,split,leaf,budget,features,seed,p
    real(dp),intent(in)::decrease,alpha,fraction
    call require(depth>=0.and.split>=2.and.leaf>=1,'invalid forest tree size controls')
    call require(budget>=0.and.budget/=1,'forest max_leaf_nodes must be zero or at least two')
    call require(features>=0,'invalid forest max_features')
    call require(seed>=0,'forest random_state must be nonnegative')
    call require(ieee_is_finite(decrease),'forest impurity decrease must be finite')
    call require(decrease>=0,'forest impurity decrease must be nonnegative')
    call require(ieee_is_finite(alpha),'forest ccp_alpha must be finite')
    call require(alpha>=0,'forest ccp_alpha must be nonnegative')
    call require(ieee_is_finite(fraction),'forest minimum weighted leaf fraction must be finite')
    call require(fraction>=0.and.fraction<=.5_dp,'forest minimum weighted leaf fraction must be in [0,0.5]')
  end subroutine
  subroutine check_forest_training(x,n,criterion)
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::n
    character(*),intent(in)::criterion
    integer::i,j
    call require(size(x,1)>0.and.size(x,2)>0,'forest X must be nonempty')
    call require(size(x,1)==n,'forest X and y sample counts differ')
    call require(all(ieee_is_finite(x).or.ieee_is_nan(x)),'forest training features contain infinity')
    if(criterion=='absolute_error') &
      call require(all(ieee_is_finite(x)),'absolute-error forests reject missing training features')
    do j=1,size(x,2)
      do i=1,size(x,1)
        if(ieee_is_nan(x(i,j)))cycle
        call require(abs(x(i,j))<=real(huge(0._real32),dp),'forest training features exceed float32 range')
      end do
    end do
  end subroutine
  subroutine forest_classifier_fit(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_classifier_fit_body(self,x,reshape(y,[size(y),1]),sample_weight,random_stream=random_state)
  end subroutine
  subroutine forest_classifier_fit_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_classifier_fit_body(self,x,y,sample_weight,random_stream=random_state)
  end subroutine
  subroutine forest_classifier_fit_body(self,x,y,sample_weight,sparse_design,random_stream)
    class(random_forest_classifier), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(csc_matrix),optional,intent(in)::sparse_design
    type(csr_matrix)::oob_design,sparse_query
    type(decision_tree_classifier),allocatable::grown(:)
    logical::recompute_oob
    integer::old,control_seed
    type(legacy_random_state),optional,target,intent(inout)::random_stream
    type(legacy_random_state),target::local_seeds
    type(legacy_random_state),pointer::seeds
    type(legacy_random_state)::draws
    real(dp) :: w(size(y,1)),tree_weights(size(y,1)),normalizer
    real(dp), allocatable :: factors(:)
    integer :: i,j,k,c,n,p,q,features,seed,ns,nontrivial,at,counts(size(y,1)),encoded(size(y,1),size(y,2))
    integer, allocatable :: indices(:),forest_seeds(:),unsampled(:),oob_labels(:,:),new_oob_counts(:)
    type(tree_probability),allocatable::oob(:),prob(:)
    real(dp),allocatable::query(:,:)
    if(.not.present(sparse_design))call check_forest_training(x,size(y,1),self%criterion)
    call require(self%n_estimators>0,'forest needs positive n_estimators')
    features=self%feature_control_%resolve(self%max_features,size(x,2),.true.)
    ns=forest_sample_count(size(y,1),self%max_samples,self%fractional_samples_,self%max_samples_fraction_,self%bootstrap)
    call require(any(self%class_weight==[character(20)::'none','balanced','balanced_subsample']),'invalid forest class weight mode')
    call require(.not.(allocated(self%class_weight_values).and.self%class_weight/='none'), &
      'forest class weight map conflicts with preset')
    q=size(y,2);call require(q>0,'forest targets require at least one output')
    old=0
    if(self%warm_start.and.allocated(self%estimators_))old=size(self%estimators_)
    call require(self%n_estimators>=old,'warm-start n_estimators cannot decrease')
    if(old>0)then
      call require(size(x,2)==self%n_features_in_,'warm-start forest feature count must remain unchanged')
      call require(q==self%n_outputs_,'warm-start forest output count must remain unchanged')
    end if
    recompute_oob=self%oob_score.and.(self%n_estimators>old.or..not.allocated(self%oob_counts_))
    control_seed=self%random_state;if(present(random_stream))control_seed=0
    call check_forest_controls(self%max_depth, &
      self%split_control_%resolve(self%min_samples_split,size(y,1),2,.true.), &
      self%leaf_control_%resolve(self%min_samples_leaf,size(y,1),1,.false.),self%max_leaf_nodes, &
      self%max_features,control_seed,self%min_impurity_decrease,self%ccp_alpha,self%min_weight_fraction_leaf,size(x,2))
    call require(any(self%criterion==['gini    ','entropy ','log_loss']),'unknown forest classification criterion')
    call require(self%bootstrap.or..not.self%oob_score,'forest OOB scoring requires bootstrap')
    call require(.not.(allocated(self%class_weight_values).and.allocated(self%class_weight_values_multi)), &
      'forest scalar and per-output class weight maps conflict')
    call require(.not.(allocated(self%class_weight_values_multi).and.self%class_weight/='none'), &
      'forest per-output class weight maps conflict with preset')
    if(allocated(self%class_weight_values))call require(q==1,'joint forest class weights require per-output maps')
    if(allocated(self%classes_multi_))deallocate(self%classes_multi_,self%n_classes_multi_)
    allocate(self%classes_multi_(q),self%n_classes_multi_(q));self%n_outputs_=q
    do k=1,q
      self%classes_multi_(k)%values=unique_labels(y(:,k));self%n_classes_multi_(k)=size(self%classes_multi_(k)%values)
      do j=1,size(y,1);encoded(j,k)=label_index(self%classes_multi_(k)%values,y(j,k))-1;end do
    end do
    self%classes_=self%classes_multi_(1)%values;self%n_classes_=self%n_classes_multi_(1)
    w=1
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y,1),'forest sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'forest sample weights must be finite')
      w=sample_weight
    end if
    if(allocated(self%class_weight_values)) then
      factors=compute_sample_weight(y(:,1),class_weight=self%class_weight_values)
    else if(allocated(self%class_weight_values_multi)) then
      factors=compute_sample_weight(y,class_weight=self%class_weight_values_multi)
    else if(self%class_weight=='balanced'.or.(self%class_weight=='balanced_subsample'.and..not.self%bootstrap)) then
      factors=compute_sample_weight(y,mode='balanced')
    end if
    if(allocated(factors)) then
      do j=1,size(y,1)
        w(j)=ieee_product(w(j),factors(j))
      end do
    end if
    n=size(y,1);p=size(x,2);self%n_features_in_=p
    self%n_samples_fit_=n;self%n_samples_bootstrap_=ns
    if(present(sparse_design).and.recompute_oob)then
      oob_design=csr_from_csc(sparse_design)
    end if
    allocate(indices(ns))
    if(present(random_stream))then
      seeds=>random_stream
    else
      call local_seeds%seed(self%random_state);seeds=>local_seeds
    end if
    allocate(forest_seeds(self%n_estimators))
    if(.not.present(random_stream).or.self%n_estimators>old)then
      do i=1,self%n_estimators
        forest_seeds(i)=seeds%integer_index(2147483647)-1
      end do
    end if

    if(old==0)then
      if(allocated(self%estimators_))deallocate(self%estimators_)
      allocate(self%estimators_(self%n_estimators))
    else if(self%n_estimators>old)then
      allocate(grown(self%n_estimators));grown(:old)=self%estimators_
      call move_alloc(grown,self%estimators_)
    end if
    self%feature_importances_=spread(0._dp,1,p);nontrivial=0
    do i=1,self%n_estimators
      if(present(random_stream).and.old==self%n_estimators)then
        seed=self%estimators_(i)%random_state
      else
        seed=forest_seeds(i)
      end if
      if(i>old)then
      tree_weights=w
      if(self%bootstrap) then
        call draws%seed(seed);counts=0
        do j=1,ns
          at=draws%integer_index(n);counts(at)=counts(at)+1;indices(j)=at
        end do
        do j=1,n
          tree_weights(j)=ieee_product(w(j),real(counts(j),dp))
        end do
        if(self%class_weight=='balanced_subsample') then
          factors=compute_sample_weight(encoded,mode='balanced',indices=indices)
          do j=1,n
            tree_weights(j)=ieee_product(tree_weights(j),factors(j))
          end do
        end if
      end if
      self%estimators_(i)%criterion=self%criterion
      self%estimators_(i)%max_depth=self%max_depth
      self%estimators_(i)%min_samples_leaf=self%min_samples_leaf
      if(self%leaf_control_%fractional(self%min_samples_leaf)) &
        call self%estimators_(i)%set_min_samples_leaf(self%leaf_control_%value())
      self%estimators_(i)%min_samples_split=self%min_samples_split
      if(self%split_control_%fractional(self%min_samples_split)) &
        call self%estimators_(i)%set_min_samples_split(self%split_control_%value())
      call self%estimators_(i)%set_max_features(features)
      self%estimators_(i)%max_leaf_nodes=self%max_leaf_nodes
      self%estimators_(i)%min_weight_fraction_leaf=self%min_weight_fraction_leaf
      self%estimators_(i)%ccp_alpha=self%ccp_alpha
      self%estimators_(i)%min_impurity_decrease=self%min_impurity_decrease
      self%estimators_(i)%random_thresholds=self%random_thresholds
      self%estimators_(i)%random_state=seed
      if(allocated(self%monotonic_cst))self%estimators_(i)%monotonic_cst=self%monotonic_cst
      if(present(sparse_design))then
        call fit_forest_tree(self%estimators_(i),sparse_design,encoded,tree_weights)
      else
        call fit_forest_tree(self%estimators_(i),x,encoded,tree_weights)
      end if
      end if
      if(self%estimators_(i)%node_count_>1) then
        nontrivial=nontrivial+1
        do j=1,p
          self%feature_importances_(j)=ieee_difference(self%feature_importances_(j), &
            -self%estimators_(i)%feature_importances_(j))
        end do
      end if
    end do
    if(nontrivial>0)then
    do j=1,p
      self%feature_importances_(j)=ieee_quotient(self%feature_importances_(j),real(nontrivial,dp))
    end do
    normalizer=ieee_total(self%feature_importances_)
    do j=1,p
      self%feature_importances_(j)=ieee_quotient(self%feature_importances_(j),normalizer)
    end do
    end if
    if(recompute_oob)then
      ! sklearn validates OOB target types after every new tree has fitted.
      if(q>1)then
        call require(all(self%n_classes_multi_<=2),'multiclass-multioutput forest OOB scoring is unsupported')
      end if
      allocate(oob(q),new_oob_counts(n));new_oob_counts=0
      do k=1,q;allocate(oob(k)%values(n,self%n_classes_));oob(k)%values=0;end do
      do i=1,self%n_estimators
        if(q>1)call require(all(self%estimators_(i)%n_classes_==self%estimators_(i)%n_classes_(1)), &
          'forest OOB class widths must agree')
        call draws%seed(self%estimators_(i)%random_state);counts=0
        do j=1,ns
          at=draws%integer_index(n);counts(at)=counts(at)+1
        end do
        unsampled=pack([(j,j=1,n)],counts==0)
        if(size(unsampled)>0)then
          if(present(sparse_design))then
            sparse_query=sparse_rows(oob_design,unsampled)
            prob=self%estimators_(i)%predict_proba_multi(sparse_query,check_input=.false.)
          else
          query=x(unsampled,:);prob=self%estimators_(i)%predict_proba_multi(query,check_input=.false.)
          end if
          do j=1,size(unsampled)
            at=unsampled(j);new_oob_counts(at)=new_oob_counts(at)+1
            do k=1,q
              call require(size(prob(k)%values,2)==1.or.size(prob(k)%values,2)==self%n_classes_, &
                'warm-start forest class probabilities cannot broadcast')
              do c=1,self%n_classes_
                oob(k)%values(at,c)=ieee_difference(oob(k)%values(at,c),-prob(k)%values(j,min(c,size(prob(k)%values,2))))
              end do
            end do
          end do
        end if
      end do
      allocate(oob_labels(n,q))
      do k=1,q
        do j=1,n
          do c=1,self%n_classes_
            oob(k)%values(j,c)=ieee_quotient(oob(k)%values(j,c),real(max(1,new_oob_counts(j)),dp))
          end do
          oob_labels(j,k)=ieee_argmax(oob(k)%values(j,:))-1
        end do
      end do
      ! Preserve previously published OOB attributes when a recomputation fails.
      if(allocated(self%oob_decision_function_))deallocate(self%oob_decision_function_)
      if(allocated(self%oob_decision_function_multi_))deallocate(self%oob_decision_function_multi_)
      self%oob_counts_=new_oob_counts
      if(q==1)then
        self%oob_decision_function_=oob(1)%values
        self%oob_score_=accuracy_score(encoded(:,1),oob_labels(:,1))
      else
        self%oob_decision_function_multi_=oob
        self%oob_score_=accuracy_score(encoded,oob_labels)
      end if
    end if
  end subroutine
  subroutine extra_classifier_fit(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(extra_trees_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    if(.not.self%bootstrap_set_)self%bootstrap=.false.
    self%random_thresholds=.true.
    call forest_classifier_fit(self,x,y,sample_weight,random_state=random_state)
  end subroutine
  subroutine extra_classifier_fit_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(extra_trees_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    if(.not.self%bootstrap_set_)self%bootstrap=.false.
    self%random_thresholds=.true.
    call forest_classifier_fit_multi(self,x,y,sample_weight,random_state=random_state)
  end subroutine
  subroutine forest_classifier_set_bootstrap(self,value)
    class(random_forest_classifier),intent(inout)::self
    logical,intent(in)::value
    self%bootstrap=value;self%bootstrap_set_=.true.
  end subroutine
  function forest_classifier_samples(self)result(indices)
    class(random_forest_classifier),intent(in)::self
    integer,allocatable::indices(:,:)
    type(legacy_random_state)::draws
    integer::i,j,n
    call require(allocated(self%estimators_),'forest is not fitted')
    n=self%n_samples_fit_
    if(self%bootstrap)then
      allocate(indices(self%n_samples_bootstrap_,size(self%estimators_)))
      do i=1,size(self%estimators_)
        call draws%seed(self%estimators_(i)%random_state)
        do j=1,self%n_samples_bootstrap_;indices(j,i)=draws%integer_index(n);end do
      end do
    else
      allocate(indices(n,size(self%estimators_)))
      do i=1,size(self%estimators_);indices(:,i)=[(j,j=1,n)];end do
    end if
  end function
  function forest_proba_multi(self,x)result(prob)
    class(random_forest_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(tree_probability),allocatable::prob(:),part(:)
    integer::t,k,i,c
    call require(allocated(self%estimators_),'forest is not fitted')
    call check_tree_queries(self%estimators_(1),x)
    allocate(prob(self%n_outputs_))
    do k=1,self%n_outputs_
      allocate(prob(k)%values(size(x,1),self%n_classes_multi_(k)));prob(k)%values=0
    end do
    do t=1,size(self%estimators_)
      part=self%estimators_(t)%predict_proba_multi(x,check_input=.false.)
      do k=1,self%n_outputs_
        call require(size(part(k)%values,2)==1.or.size(part(k)%values,2)==self%n_classes_multi_(k), &
          'warm-start forest class probabilities cannot broadcast')
        do c=1,self%n_classes_multi_(k)
          do i=1,size(x,1)
            prob(k)%values(i,c)=ieee_difference(prob(k)%values(i,c),-part(k)%values(i,min(c,size(part(k)%values,2))))
          end do
        end do
      end do
    end do
    do k=1,self%n_outputs_
      do c=1,self%n_classes_multi_(k)
        do i=1,size(x,1)
          prob(k)%values(i,c)=ieee_quotient(prob(k)%values(i,c),real(size(self%estimators_),dp))
        end do
      end do
    end do
  end function
  function forest_log_proba_multi(self,x)result(prob)
    class(random_forest_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(tree_probability),allocatable::prob(:)
    integer::k,i,c
    prob=self%predict_proba_multi(x)
    do k=1,size(prob)
      do c=1,size(prob(k)%values,2)
        do i=1,size(x,1)
          if(ieee_is_nan(prob(k)%values(i,c)))cycle
          if(prob(k)%values(i,c)==0)then
            prob(k)%values(i,c)=ieee_value(0._dp,ieee_negative_inf)
          else if(prob(k)%values(i,c)>0)then
            prob(k)%values(i,c)=log(prob(k)%values(i,c))
          else
            prob(k)%values(i,c)=ieee_value(0._dp,ieee_quiet_nan)
          end if
        end do
      end do
    end do
  end function
  function forest_classifier_predict_multi(self,x)result(y)
    class(random_forest_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::y(:,:)
    type(tree_probability),allocatable::prob(:)
    integer::i,k
    prob=self%predict_proba_multi(x);allocate(y(size(x,1),self%n_outputs_))
    do k=1,self%n_outputs_
      do i=1,size(x,1);y(i,k)=self%classes_multi_(k)%values(ieee_argmax(prob(k)%values(i,:)));end do
    end do
  end function
  real(dp)function forest_classifier_score_multi(self,x,y,sample_weight)result(value)
    class(random_forest_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=accuracy_score(y,self%predict_multi(x),sample_weight=sample_weight)
  end function
  function forest_proba(self,x) result(prob)
    class(random_forest_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prob(:,:),tree_prob(:,:)
    integer :: i,j,c
    call require(self%n_outputs_==1,'joint forest probabilities require predict_proba_multi')
    call require(allocated(self%estimators_),'forest is not fitted')
    call check_tree_queries(self%estimators_(1),x)
    allocate(prob(size(x,1),self%n_classes_));prob=0
    do i=1,size(self%estimators_)
      tree_prob=self%estimators_(i)%predict_proba(x,check_input=.false.)
      call require(size(tree_prob,2)==1.or.size(tree_prob,2)==self%n_classes_, &
        'warm-start forest class probabilities cannot broadcast')
      do c=1,self%n_classes_
        do j=1,size(x,1)
          prob(j,c)=ieee_difference(prob(j,c),-tree_prob(j,min(c,size(tree_prob,2))))
        end do
      end do
    end do
    do c=1,self%n_classes_
      do j=1,size(x,1)
        prob(j,c)=ieee_quotient(prob(j,c),real(size(self%estimators_),dp))
      end do
    end do
  end function
  function forest_log_proba(self,x) result(prob)
    class(random_forest_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prob(:,:)
    integer :: i,j
    prob=self%predict_proba(x)
    do j=1,size(prob,2)
      do i=1,size(prob,1)
        if(ieee_is_nan(prob(i,j))) cycle
        if(prob(i,j)==0) then
          prob(i,j)=ieee_value(0._dp,ieee_negative_inf)
        else if(prob(i,j)>0) then
          prob(i,j)=log(prob(i,j))
        else
          prob(i,j)=ieee_value(0._dp,ieee_quiet_nan)
        end if
      end do
    end do
  end function
  function stack_decision_paths(parts,n_nodes_ptr) result(indicator)
    type(csr_matrix), intent(in) :: parts(:)
    integer, allocatable, optional, intent(out) :: n_nodes_ptr(:)
    type(csr_matrix) :: indicator
    integer :: offsets(size(parts)+1),i,t,j,k
    integer(int64) :: columns,stored
    columns=0;stored=0;offsets(1)=0
    do t=1,size(parts)
      columns=columns+int(parts(t)%n_cols,int64);stored=stored+size(parts(t)%data,kind=int64)
      call require(columns<=int(huge(1),int64),'forest decision-path columns exceed integer range')
      call require(stored<int(huge(1),int64),'forest decision-path stored count exceeds integer range')
      offsets(t+1)=int(columns)
    end do
    indicator%n_rows=parts(1)%n_rows;indicator%n_cols=int(columns)
    allocate(indicator%indptr(indicator%n_rows+1),indicator%indices(int(stored)),indicator%data(int(stored)))
    indicator%data=1;indicator%indptr(1)=1;k=1
    do i=1,indicator%n_rows
      do t=1,size(parts)
        do j=parts(t)%indptr(i),parts(t)%indptr(i+1)-1
          indicator%indices(k)=offsets(t)+parts(t)%indices(j);k=k+1
        end do
      end do
      indicator%indptr(i+1)=k
    end do
    if(present(n_nodes_ptr)) n_nodes_ptr=offsets
    call indicator%validate()
  end function
  function forest_classifier_path(self,x,n_nodes_ptr) result(indicator)
    class(random_forest_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable, optional, intent(out) :: n_nodes_ptr(:)
    type(csr_matrix) :: indicator
    type(csr_matrix), allocatable :: parts(:)
    integer :: t
    call require(allocated(self%estimators_),'forest is not fitted')
    call check_tree_queries(self%estimators_(1),x)
    allocate(parts(size(self%estimators_)))
    do t=1,size(parts)
      parts(t)=self%estimators_(t)%decision_path(x,check_input=.false.)
    end do
    indicator=stack_decision_paths(parts,n_nodes_ptr)
  end function
  function forest_regressor_path(self,x,n_nodes_ptr) result(indicator)
    class(random_forest_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable, optional, intent(out) :: n_nodes_ptr(:)
    type(csr_matrix) :: indicator
    type(csr_matrix), allocatable :: parts(:)
    integer :: t
    call require(allocated(self%estimators_),'forest is not fitted')
    call check_tree_queries(self%estimators_(1),x)
    allocate(parts(size(self%estimators_)))
    do t=1,size(parts)
      parts(t)=self%estimators_(t)%decision_path(x,check_input=.false.)
    end do
    indicator=stack_decision_paths(parts,n_nodes_ptr)
  end function
  function forest_classifier_apply(self,x) result(leaves)
    class(random_forest_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: leaves(:,:)
    integer :: i
    call require(allocated(self%estimators_),'forest is not fitted')
    call check_tree_queries(self%estimators_(1),x)
    allocate(leaves(size(x,1),size(self%estimators_)))
    do i=1,size(self%estimators_)
      leaves(:,i)=self%estimators_(i)%apply(x,check_input=.false.)
    end do
  end function
  function forest_classifier_predict(self,x) result(y)
    class(random_forest_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: y(size(x,1)),i
    real(dp), allocatable :: prob(:,:)
    call require(self%n_outputs_==1,'joint forest prediction requires predict_multi')
    prob=self%predict_proba(x)
    do i=1,size(y)
      y(i)=self%classes_(ieee_argmax(prob(i,:)))
    end do
  end function
  real(dp) function forest_classifier_score(self,x,y,sample_weight) result(v)
    class(random_forest_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    integer :: predicted(size(x,1))
    real(dp) :: mass
    predicted=self%predict(x)
    call require(size(y)==size(predicted),'forest score target length mismatch')
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y),'forest score weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'forest score weights must be finite')
      mass=ieee_total(sample_weight)
      if(.not.ieee_is_nan(mass)) call require(mass/=0,'forest score weights must have a nonzero sum')
    end if
    v=ieee_mean(merge(1._dp,0._dp,y==predicted),sample_weight)
  end function
  subroutine forest_fit_rng_dm(self,x,y,random_stream,sample_weight)
    class(random_forest_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    type(legacy_random_state),target,intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    select type(self)
    class is(extra_trees_regressor)
      if(.not.self%bootstrap_set_)self%bootstrap=.false.
      self%random_thresholds=.true.
    end select
    call require(size(y,2)>0,'forest targets require at least one output')
    call forest_regressor_fit_body(self,x,y(:,1),sample_weight,targets=y,random_stream=random_stream)
  end subroutine
  subroutine forest_fit_rng_cm(self,x,y,random_stream,sample_weight)
    class(random_forest_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    type(legacy_random_state),target,intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    type(csc_matrix)::design
    real(dp),allocatable::dummy(:,:)
    call require(size(y,2)>0,'forest targets require at least one output')
    design=prepare_tree_training_csc(x,size(y,1));allocate(dummy(0,x%n_cols))
    select type(self)
    class is(extra_trees_regressor)
      if(.not.self%bootstrap_set_)self%bootstrap=.false.
      self%random_thresholds=.true.
    end select
    call forest_regressor_fit_body(self,dummy,y(:,1),sample_weight,targets=y,sparse_design=design,random_stream=random_stream)
  end subroutine
  subroutine forest_fit_rng_dv(self,x,y,random_stream,sample_weight)
    class(random_forest_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    type(legacy_random_state),target,intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_fit_rng_dm(self,x,reshape(y,[size(y),1]),random_stream,sample_weight)
  end subroutine
  subroutine forest_fit_rng_cv(self,x,y,random_stream,sample_weight)
    class(random_forest_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    type(legacy_random_state),target,intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_fit_rng_cm(self,x,reshape(y,[size(y),1]),random_stream,sample_weight)
  end subroutine
  subroutine forest_fit_rng_sv(self,x,y,random_stream,sample_weight)
    class(random_forest_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    type(legacy_random_state),target,intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_fit_rng_cv(self,csc_from_csr(x),y,random_stream,sample_weight)
  end subroutine
  subroutine forest_fit_rng_sm(self,x,y,random_stream,sample_weight)
    class(random_forest_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    type(legacy_random_state),target,intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_fit_rng_cm(self,csc_from_csr(x),y,random_stream,sample_weight)
  end subroutine
  subroutine forest_regressor_fit(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    call forest_regressor_fit_body(self,x,y,sample_weight,random_stream=random_state)
  end subroutine
  subroutine forest_regressor_fit_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call check_forest_training(x,size(y,1),self%criterion);call require(size(y,2)>0,'forest targets require at least one output')
    call forest_regressor_fit_body(self,x,y(:,1),sample_weight,targets=y,random_stream=random_state)
  end subroutine
  subroutine forest_regressor_fit_body(self,x,y,sample_weight,targets,sparse_design,random_stream)
    class(random_forest_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    real(dp),optional,intent(in)::sample_weight(:),targets(:,:)
    type(csc_matrix),optional,intent(in)::sparse_design
    type(csr_matrix)::oob_design,sparse_query
    type(decision_tree_regressor),allocatable::grown(:)
    logical::recompute_oob
    integer::old,control_seed
    type(legacy_random_state),optional,target,intent(inout)::random_stream
    type(legacy_random_state),target::local_seeds
    type(legacy_random_state),pointer::seeds
    type(legacy_random_state)::draws
    real(dp) :: w(size(y)),tree_weights(size(y)),normalizer
    real(dp),allocatable::oob(:,:),prediction(:,:),query(:,:)
    integer,allocatable::unsampled(:),forest_seeds(:)
    integer :: i,j,k,n,p,seed,ns,nontrivial,at,counts(size(y)),q,features
    if(.not.present(sparse_design))call check_forest_training(x,size(y),self%criterion)
    call check_x(reshape(y,[size(y),1]))
    call require(self%n_estimators>0,'forest needs positive n_estimators')
    features=self%feature_control_%resolve(self%max_features,size(x,2),.false.)
    ns=forest_sample_count(size(y),self%max_samples,self%fractional_samples_,self%max_samples_fraction_,self%bootstrap)
    call require(self%bootstrap.or..not.self%oob_score,'forest OOB scoring requires bootstrap')
    q=1
    if(present(targets))then
      call check_x(targets);call require(size(targets,1)==size(y),'forest target row mismatch')
      q=size(targets,2)
    end if
    old=0
    if(self%warm_start.and.allocated(self%estimators_))old=size(self%estimators_)
    call require(self%n_estimators>=old,'warm-start n_estimators cannot decrease')
    if(old>0)then
      call require(size(x,2)==self%n_features_in_,'warm-start forest feature count must remain unchanged')
      call require(q==self%n_outputs_,'warm-start forest output count must remain unchanged')
    end if
    recompute_oob=self%oob_score.and.(self%n_estimators>old.or..not.allocated(self%oob_counts_))
    control_seed=self%random_state;if(present(random_stream))control_seed=0
    call check_forest_controls(self%max_depth, &
      self%split_control_%resolve(self%min_samples_split,size(y),2,.true.), &
      self%leaf_control_%resolve(self%min_samples_leaf,size(y),1,.false.),self%max_leaf_nodes, &
      self%max_features,control_seed,self%min_impurity_decrease,self%ccp_alpha,self%min_weight_fraction_leaf,size(x,2))
    call require(any(self%criterion==[character(16)::'squared_error','friedman_mse','absolute_error','poisson']), &
      'unknown forest regression criterion')
    if(self%criterion=='poisson')then
      if(present(targets))then
        call require(all(targets>=0),'Poisson forest targets must be nonnegative')
        call require(ieee_total(reshape(targets,[size(targets)]))>0,'Poisson forest target sum must be positive')
      else
        call require(all(y>=0),'Poisson forest targets must be nonnegative')
        call require(ieee_total(y)>0,'Poisson forest target sum must be positive')
      end if
    end if
    self%n_outputs_=q
    if(recompute_oob)then
      self%oob_score_=0
    if(allocated(self%oob_prediction_))deallocate(self%oob_prediction_)
    if(allocated(self%oob_prediction_multi_))deallocate(self%oob_prediction_multi_)
    if(allocated(self%oob_counts_))deallocate(self%oob_counts_)
    end if
    w=1
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y),'forest sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'forest sample weights must be finite')
      w=sample_weight
    end if
    n=size(y);p=size(x,2);self%n_features_in_=p
    self%n_samples_fit_=n;self%n_samples_bootstrap_=ns
    if(present(sparse_design).and.recompute_oob)then
      oob_design=csr_from_csc(sparse_design)
    end if
    if(recompute_oob)then
      allocate(oob(n,q),self%oob_counts_(n));oob=0;self%oob_counts_=0
    end if
    if(present(random_stream))then
      seeds=>random_stream
    else
      call local_seeds%seed(self%random_state);seeds=>local_seeds
    end if
    allocate(forest_seeds(self%n_estimators))
    if(.not.present(random_stream).or.self%n_estimators>old)then
      do i=1,self%n_estimators
        forest_seeds(i)=seeds%integer_index(2147483647)-1
      end do
    end if
    if(old==0)then
      if(allocated(self%estimators_))deallocate(self%estimators_)
      allocate(self%estimators_(self%n_estimators))
    else if(self%n_estimators>old)then
      allocate(grown(self%n_estimators));grown(:old)=self%estimators_
      call move_alloc(grown,self%estimators_)
    end if
    self%feature_importances_=spread(0._dp,1,p);nontrivial=0
    do i=1,self%n_estimators
      ! Source warm-start no-op fits do not advance the supplied stream.
      if(present(random_stream).and.old==self%n_estimators)then
        seed=self%estimators_(i)%random_state
      else
        seed=forest_seeds(i)
      end if
      if(i>old)then
      tree_weights=w
      if(self%bootstrap) then
        call draws%seed(seed);counts=0
        do j=1,ns
          at=draws%integer_index(n);counts(at)=counts(at)+1
        end do
        do j=1,n
          tree_weights(j)=ieee_product(w(j),real(counts(j),dp))
        end do
      end if
      self%estimators_(i)%criterion=self%criterion
      self%estimators_(i)%max_depth=self%max_depth
      self%estimators_(i)%min_samples_leaf=self%min_samples_leaf
      if(self%leaf_control_%fractional(self%min_samples_leaf)) &
        call self%estimators_(i)%set_min_samples_leaf(self%leaf_control_%value())
      self%estimators_(i)%min_samples_split=self%min_samples_split
      if(self%split_control_%fractional(self%min_samples_split)) &
        call self%estimators_(i)%set_min_samples_split(self%split_control_%value())
      call self%estimators_(i)%set_max_features(features)
      self%estimators_(i)%max_leaf_nodes=self%max_leaf_nodes
      self%estimators_(i)%min_weight_fraction_leaf=self%min_weight_fraction_leaf
      self%estimators_(i)%ccp_alpha=self%ccp_alpha
      self%estimators_(i)%min_impurity_decrease=self%min_impurity_decrease
      self%estimators_(i)%random_thresholds=self%random_thresholds
      self%estimators_(i)%random_state=seed
      if(allocated(self%monotonic_cst))self%estimators_(i)%monotonic_cst=self%monotonic_cst
      if(present(sparse_design))then
        if(present(targets))then
          call fit_forest_tree(self%estimators_(i),sparse_design,targets,tree_weights)
        else
          call fit_forest_tree(self%estimators_(i),sparse_design,reshape(y,[size(y),1]),tree_weights)
        end if
      else
      if(present(targets))then
        call fit_forest_tree(self%estimators_(i),x,targets,tree_weights)
      else
        call fit_forest_tree(self%estimators_(i),x,reshape(y,[size(y),1]),tree_weights)
      end if
      end if
      end if
      if(recompute_oob)then
        if(i<=old)then
          call draws%seed(self%estimators_(i)%random_state);counts=0
          do j=1,ns
            at=draws%integer_index(n);counts(at)=counts(at)+1
          end do
        end if
        unsampled=pack([(j,j=1,n)],counts==0)
        if(size(unsampled)>0)then
          if(present(sparse_design))then
            sparse_query=sparse_rows(oob_design,unsampled)
            prediction=self%estimators_(i)%predict_multi(sparse_query,check_input=.false.)
          else
          query=x(unsampled,:);prediction=self%estimators_(i)%predict_multi(query,check_input=.false.)
          end if
          do j=1,size(unsampled)
            at=unsampled(j);self%oob_counts_(at)=self%oob_counts_(at)+1
            do k=1,q;oob(at,k)=ieee_difference(oob(at,k),-prediction(j,k));end do
          end do
        end if
      end if
      if(self%estimators_(i)%node_count_>1) then
        nontrivial=nontrivial+1
        do j=1,p
          self%feature_importances_(j)=ieee_difference(self%feature_importances_(j), &
            -self%estimators_(i)%feature_importances_(j))
        end do
      end if
    end do
    if(nontrivial>0)then
      do j=1,p
        self%feature_importances_(j)=ieee_quotient(self%feature_importances_(j),real(nontrivial,dp))
      end do
      normalizer=ieee_total(self%feature_importances_)
      do j=1,p
        self%feature_importances_(j)=ieee_quotient(self%feature_importances_(j),normalizer)
      end do
    end if
    if(recompute_oob)then
      do j=1,n
        do k=1,q;oob(j,k)=ieee_quotient(oob(j,k),real(max(1,self%oob_counts_(j)),dp));end do
      end do
      if(q==1)then
        self%oob_prediction_=oob(:,1);self%oob_score_=r2_score(y,self%oob_prediction_)
      else
        self%oob_prediction_multi_=oob;self%oob_score_=r2_score(targets,oob)
      end if
    end if
  end subroutine
  subroutine extra_regressor_fit(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(extra_trees_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    if(.not.self%bootstrap_set_)self%bootstrap=.false.
    self%random_thresholds=.true.
    call forest_regressor_fit(self,x,y,sample_weight,random_state=random_state)
  end subroutine
  subroutine extra_regressor_fit_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(extra_trees_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    if(.not.self%bootstrap_set_)self%bootstrap=.false.
    self%random_thresholds=.true.
    call forest_regressor_fit_multi(self,x,y,sample_weight,random_state=random_state)
  end subroutine
  subroutine forest_regressor_set_bootstrap(self,value)
    class(random_forest_regressor),intent(inout)::self
    logical,intent(in)::value
    self%bootstrap=value;self%bootstrap_set_=.true.
  end subroutine
  function forest_regressor_samples(self)result(indices)
    class(random_forest_regressor),intent(in)::self
    integer,allocatable::indices(:,:)
    type(legacy_random_state)::draws
    integer::i,j,n
    call require(allocated(self%estimators_),'forest is not fitted')
    n=self%n_samples_fit_
    if(self%bootstrap)then
      allocate(indices(self%n_samples_bootstrap_,size(self%estimators_)))
      do i=1,size(self%estimators_)
        call draws%seed(self%estimators_(i)%random_state)
        do j=1,self%n_samples_bootstrap_;indices(j,i)=draws%integer_index(n);end do
      end do
    else
      allocate(indices(n,size(self%estimators_)))
      do i=1,size(self%estimators_);indices(:,i)=[(j,j=1,n)];end do
    end if
  end function
  function forest_regressor_predict(self,x) result(y)
    class(random_forest_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: y(size(x,1)),values(size(x,1))
    integer :: i,j
    call require(self%n_outputs_==1,'joint forest prediction requires predict_multi')
    call require(allocated(self%estimators_),'forest is not fitted');y=0
    call check_tree_queries(self%estimators_(1),x)
    do i=1,size(self%estimators_)
      values=self%estimators_(i)%predict(x,check_input=.false.)
      do j=1,size(y)
        y(j)=ieee_difference(y(j),-values(j))
      end do
    end do
    do j=1,size(y)
      y(j)=ieee_quotient(y(j),real(size(self%estimators_),dp))
    end do
  end function
  function forest_regressor_predict_multi(self,x)result(y)
    class(random_forest_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::y(:,:),values(:,:)
    integer::i,j,k
    call require(allocated(self%estimators_),'forest is not fitted')
    call check_tree_queries(self%estimators_(1),x)
    allocate(y(size(x,1),self%n_outputs_));y=0
    do i=1,size(self%estimators_)
      values=self%estimators_(i)%predict_multi(x,check_input=.false.)
      do k=1,self%n_outputs_
        do j=1,size(x,1);y(j,k)=ieee_difference(y(j,k),-values(j,k));end do
      end do
    end do
    do k=1,self%n_outputs_
      do j=1,size(x,1);y(j,k)=ieee_quotient(y(j,k),real(size(self%estimators_),dp));end do
    end do
  end function
  real(dp)function forest_regressor_score_multi(self,x,y,sample_weight)result(value)
    class(random_forest_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict_multi(x),sample_weight=sample_weight)
  end function
  function forest_regressor_apply(self,x) result(leaves)
    class(random_forest_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: leaves(:,:)
    integer :: i
    call require(allocated(self%estimators_),'forest is not fitted')
    call check_tree_queries(self%estimators_(1),x)
    allocate(leaves(size(x,1),size(self%estimators_)))
    do i=1,size(self%estimators_)
      leaves(:,i)=self%estimators_(i)%apply(x,check_input=.false.)
    end do
  end function
  real(dp) function forest_regressor_score(self,x,y,sample_weight) result(v)
    class(random_forest_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp), allocatable :: predicted(:),numerators(:),denominators(:)
    real(dp) :: center,num,den,mass
    integer :: i
    predicted=self%predict(x)
    call require(size(y)==size(predicted),'forest score target length mismatch')
    call require(all(ieee_is_finite(y)),'forest regression score targets must be finite')
    call require(all(ieee_is_finite(predicted)),'forest regression score predictions must be finite')
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y),'forest score weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'forest score weights must be finite')
    end if
    if(size(y)<2) then
      v=ieee_value(0._dp,ieee_quiet_nan); return
    end if
    if(present(sample_weight)) then
      mass=ieee_total(sample_weight)
      if(.not.ieee_is_nan(mass)) call require(mass/=0,'forest score weights must have a nonzero sum')
    end if
    center=ieee_mean(y,sample_weight); allocate(numerators(size(y)),denominators(size(y)))
    do i=1,size(y)
      num=ieee_difference(y(i),predicted(i)); numerators(i)=ieee_product(num,num)
      den=ieee_difference(y(i),center); denominators(i)=ieee_product(den,den)
    end do
    num=ieee_mean(numerators,sample_weight); den=ieee_mean(denominators,sample_weight)
    v=ieee_value(0._dp,ieee_quiet_nan)
    if(ieee_is_nan(num).or.ieee_is_nan(den)) return
    v=1
    if(num/=0) then
      v=0
      if(den/=0) v=ieee_difference(1._dp,ieee_quotient(num,den))
    end if
  end function

! CSR queries share fitted tree state and dense reduction order.
  function forest_classifier_path_csr(self,x,n_nodes_ptr) result(indicator)
    class(random_forest_classifier), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    integer, allocatable, optional, intent(out) :: n_nodes_ptr(:)
    type(csr_matrix) :: indicator
    type(csr_matrix), allocatable :: parts(:)
    integer :: t
    type(csr_matrix)::query
    call require(allocated(self%estimators_),'forest is not fitted')
    query=prepare_tree_queries(x)
    call check_tree_queries(self%estimators_(1),query)
    allocate(parts(size(self%estimators_)))
    do t=1,size(parts)
      parts(t)=self%estimators_(t)%decision_path(query,check_input=.false.)
    end do
    indicator=stack_decision_paths(parts,n_nodes_ptr)
  end function
  function forest_classifier_apply_csr(self,x) result(leaves)
    class(random_forest_classifier), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    integer, allocatable :: leaves(:,:)
    integer :: i
    type(csr_matrix)::query
    call require(allocated(self%estimators_),'forest is not fitted')
    query=prepare_tree_queries(x)
    call check_tree_queries(self%estimators_(1),query)
    allocate(leaves(x%n_rows,size(self%estimators_)))
    do i=1,size(self%estimators_)
      leaves(:,i)=self%estimators_(i)%apply(query,check_input=.false.)
    end do
  end function
  function forest_classifier_predict_csr(self,x) result(y)
    class(random_forest_classifier), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    integer :: y(x%n_rows),i
    real(dp), allocatable :: prob(:,:)
    call require(self%n_outputs_==1,'joint forest prediction requires predict_multi')
    prob=self%predict_proba(x)
    do i=1,size(y)
      y(i)=self%classes_(ieee_argmax(prob(i,:)))
    end do
  end function
  function forest_classifier_predict_multi_csr(self,x)result(y)
    class(random_forest_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::y(:,:)
    type(tree_probability),allocatable::prob(:)
    integer::i,k
    prob=self%predict_proba_multi(x);allocate(y(x%n_rows,self%n_outputs_))
    do k=1,self%n_outputs_
      do i=1,x%n_rows;y(i,k)=self%classes_multi_(k)%values(ieee_argmax(prob(k)%values(i,:)));end do
    end do
  end function
  function forest_proba_csr(self,x) result(prob)
    class(random_forest_classifier), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable :: prob(:,:),tree_prob(:,:)
    integer :: i,j,c
    type(csr_matrix)::query
    call require(self%n_outputs_==1,'joint forest probabilities require predict_proba_multi')
    call require(allocated(self%estimators_),'forest is not fitted')
    query=prepare_tree_queries(x)
    call check_tree_queries(self%estimators_(1),query)
    allocate(prob(x%n_rows,self%n_classes_));prob=0
    do i=1,size(self%estimators_)
      tree_prob=self%estimators_(i)%predict_proba(query,check_input=.false.)
      call require(size(tree_prob,2)==1.or.size(tree_prob,2)==self%n_classes_, &
        'warm-start forest class probabilities cannot broadcast')
      do c=1,self%n_classes_
        do j=1,x%n_rows
          prob(j,c)=ieee_difference(prob(j,c),-tree_prob(j,min(c,size(tree_prob,2))))
        end do
      end do
    end do
    do c=1,self%n_classes_
      do j=1,x%n_rows
        prob(j,c)=ieee_quotient(prob(j,c),real(size(self%estimators_),dp))
      end do
    end do
  end function
  function forest_log_proba_csr(self,x) result(prob)
    class(random_forest_classifier), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable :: prob(:,:)
    integer :: i,j
    prob=self%predict_proba(x)
    do j=1,size(prob,2)
      do i=1,size(prob,1)
        if(ieee_is_nan(prob(i,j))) cycle
        if(prob(i,j)==0) then
          prob(i,j)=ieee_value(0._dp,ieee_negative_inf)
        else if(prob(i,j)>0) then
          prob(i,j)=log(prob(i,j))
        else
          prob(i,j)=ieee_value(0._dp,ieee_quiet_nan)
        end if
      end do
    end do
  end function
  function forest_proba_multi_csr(self,x)result(prob)
    class(random_forest_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(tree_probability),allocatable::prob(:),part(:)
    integer::t,k,i,c
    type(csr_matrix)::query
    call require(allocated(self%estimators_),'forest is not fitted')
    query=prepare_tree_queries(x)
    call check_tree_queries(self%estimators_(1),query)
    allocate(prob(self%n_outputs_))
    do k=1,self%n_outputs_
      allocate(prob(k)%values(x%n_rows,self%n_classes_multi_(k)));prob(k)%values=0
    end do
    do t=1,size(self%estimators_)
      part=self%estimators_(t)%predict_proba_multi(query,check_input=.false.)
      do k=1,self%n_outputs_
        call require(size(part(k)%values,2)==1.or.size(part(k)%values,2)==self%n_classes_multi_(k), &
          'warm-start forest class probabilities cannot broadcast')
        do c=1,self%n_classes_multi_(k)
          do i=1,x%n_rows
            prob(k)%values(i,c)=ieee_difference(prob(k)%values(i,c),-part(k)%values(i,min(c,size(part(k)%values,2))))
          end do
        end do
      end do
    end do
    do k=1,self%n_outputs_
      do c=1,self%n_classes_multi_(k)
        do i=1,x%n_rows
          prob(k)%values(i,c)=ieee_quotient(prob(k)%values(i,c),real(size(self%estimators_),dp))
        end do
      end do
    end do
  end function
  function forest_log_proba_multi_csr(self,x)result(prob)
    class(random_forest_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(tree_probability),allocatable::prob(:)
    integer::k,i,c
    prob=self%predict_proba_multi(x)
    do k=1,size(prob)
      do c=1,size(prob(k)%values,2)
        do i=1,x%n_rows
          if(ieee_is_nan(prob(k)%values(i,c)))cycle
          if(prob(k)%values(i,c)==0)then
            prob(k)%values(i,c)=ieee_value(0._dp,ieee_negative_inf)
          else if(prob(k)%values(i,c)>0)then
            prob(k)%values(i,c)=log(prob(k)%values(i,c))
          else
            prob(k)%values(i,c)=ieee_value(0._dp,ieee_quiet_nan)
          end if
        end do
      end do
    end do
  end function
  real(dp) function forest_classifier_score_csr(self,x,y,sample_weight) result(v)
    class(random_forest_classifier), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    integer :: predicted(x%n_rows)
    real(dp) :: mass
    predicted=self%predict(x)
    call require(size(y)==size(predicted),'forest score target length mismatch')
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y),'forest score weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'forest score weights must be finite')
      mass=ieee_total(sample_weight)
      if(.not.ieee_is_nan(mass)) call require(mass/=0,'forest score weights must have a nonzero sum')
    end if
    v=ieee_mean(merge(1._dp,0._dp,y==predicted),sample_weight)
  end function
  real(dp)function forest_classifier_score_multi_csr(self,x,y,sample_weight)result(value)
    class(random_forest_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=accuracy_score(y,self%predict_multi(x),sample_weight=sample_weight)
  end function
  function forest_regressor_path_csr(self,x,n_nodes_ptr) result(indicator)
    class(random_forest_regressor), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    integer, allocatable, optional, intent(out) :: n_nodes_ptr(:)
    type(csr_matrix) :: indicator
    type(csr_matrix), allocatable :: parts(:)
    integer :: t
    type(csr_matrix)::query
    call require(allocated(self%estimators_),'forest is not fitted')
    query=prepare_tree_queries(x)
    call check_tree_queries(self%estimators_(1),query)
    allocate(parts(size(self%estimators_)))
    do t=1,size(parts)
      parts(t)=self%estimators_(t)%decision_path(query,check_input=.false.)
    end do
    indicator=stack_decision_paths(parts,n_nodes_ptr)
  end function
  function forest_regressor_apply_csr(self,x) result(leaves)
    class(random_forest_regressor), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    integer, allocatable :: leaves(:,:)
    integer :: i
    type(csr_matrix)::query
    call require(allocated(self%estimators_),'forest is not fitted')
    query=prepare_tree_queries(x)
    call check_tree_queries(self%estimators_(1),query)
    allocate(leaves(x%n_rows,size(self%estimators_)))
    do i=1,size(self%estimators_)
      leaves(:,i)=self%estimators_(i)%apply(query,check_input=.false.)
    end do
  end function
  function forest_regressor_predict_csr(self,x) result(y)
    class(random_forest_regressor), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    real(dp) :: y(x%n_rows),values(x%n_rows)
    integer :: i,j
    type(csr_matrix)::query
    call require(self%n_outputs_==1,'joint forest prediction requires predict_multi')
    call require(allocated(self%estimators_),'forest is not fitted');y=0
    query=prepare_tree_queries(x)
    call check_tree_queries(self%estimators_(1),query)
    do i=1,size(self%estimators_)
      values=self%estimators_(i)%predict(query,check_input=.false.)
      do j=1,size(y)
        y(j)=ieee_difference(y(j),-values(j))
      end do
    end do
    do j=1,size(y)
      y(j)=ieee_quotient(y(j),real(size(self%estimators_),dp))
    end do
  end function
  function forest_regressor_predict_multi_csr(self,x)result(y)
    class(random_forest_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::y(:,:),values(:,:)
    integer::i,j,k
    type(csr_matrix)::query
    call require(allocated(self%estimators_),'forest is not fitted')
    query=prepare_tree_queries(x)
    call check_tree_queries(self%estimators_(1),query)
    allocate(y(x%n_rows,self%n_outputs_));y=0
    do i=1,size(self%estimators_)
      values=self%estimators_(i)%predict_multi(query,check_input=.false.)
      do k=1,self%n_outputs_
        do j=1,x%n_rows;y(j,k)=ieee_difference(y(j,k),-values(j,k));end do
      end do
    end do
    do k=1,self%n_outputs_
      do j=1,x%n_rows;y(j,k)=ieee_quotient(y(j,k),real(size(self%estimators_),dp));end do
    end do
  end function
  real(dp) function forest_regressor_score_csr(self,x,y,sample_weight) result(v)
    class(random_forest_regressor), intent(in) :: self
    real(dp), intent(in) :: y(:)
    type(csr_matrix),intent(in)::x
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp), allocatable :: predicted(:),numerators(:),denominators(:)
    real(dp) :: center,num,den,mass
    integer :: i
    predicted=self%predict(x)
    call require(size(y)==size(predicted),'forest score target length mismatch')
    call require(all(ieee_is_finite(y)),'forest regression score targets must be finite')
    call require(all(ieee_is_finite(predicted)),'forest regression score predictions must be finite')
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y),'forest score weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'forest score weights must be finite')
    end if
    if(size(y)<2) then
      v=ieee_value(0._dp,ieee_quiet_nan); return
    end if
    if(present(sample_weight)) then
      mass=ieee_total(sample_weight)
      if(.not.ieee_is_nan(mass)) call require(mass/=0,'forest score weights must have a nonzero sum')
    end if
    center=ieee_mean(y,sample_weight); allocate(numerators(size(y)),denominators(size(y)))
    do i=1,size(y)
      num=ieee_difference(y(i),predicted(i)); numerators(i)=ieee_product(num,num)
      den=ieee_difference(y(i),center); denominators(i)=ieee_product(den,den)
    end do
    num=ieee_mean(numerators,sample_weight); den=ieee_mean(denominators,sample_weight)
    v=ieee_value(0._dp,ieee_quiet_nan)
    if(ieee_is_nan(num).or.ieee_is_nan(den)) return
    v=1
    if(num/=0) then
      v=0
      if(den/=0) v=ieee_difference(1._dp,ieee_quotient(num,den))
    end if
  end function
  real(dp)function forest_regressor_score_multi_csr(self,x,y,sample_weight)result(value)
    class(random_forest_regressor),intent(in)::self
    real(dp),intent(in)::y(:,:)
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict_multi(x),sample_weight=sample_weight)
  end function
  subroutine forest_classifier_fit_csc_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csc_matrix)::design
    real(dp),allocatable::dummy(:,:)
    call require(size(y,2)>0,'forest targets require at least one output')
    design=prepare_tree_training_csc(x,size(y,1));allocate(dummy(0,x%n_cols))
    select type(self)
    class is(extra_trees_classifier)
      if(.not.self%bootstrap_set_)self%bootstrap=.false.
      self%random_thresholds=.true.
    end select
    call forest_classifier_fit_body(self,dummy,y,sample_weight,sparse_design=design,random_stream=random_state)
  end subroutine
  subroutine forest_classifier_fit_csc_single(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_classifier_fit_csc_multi(self,x,reshape(y,[size(y),1]),sample_weight,random_state=random_state)
  end subroutine
  subroutine forest_classifier_fit_csr_single(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_classifier_fit_csc_single(self,csc_from_csr(x),y,sample_weight,random_state=random_state)
  end subroutine
  subroutine forest_classifier_fit_csr_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_classifier_fit_csc_multi(self,csc_from_csr(x),y,sample_weight,random_state=random_state)
  end subroutine
  subroutine forest_regressor_fit_csc_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csc_matrix)::design
    real(dp),allocatable::dummy(:,:)
    call require(size(y,2)>0,'forest targets require at least one output')
    design=prepare_tree_training_csc(x,size(y,1));allocate(dummy(0,x%n_cols))
    select type(self)
    class is(extra_trees_regressor)
      if(.not.self%bootstrap_set_)self%bootstrap=.false.
      self%random_thresholds=.true.
    end select
    call forest_regressor_fit_body(self,dummy,y(:,1),sample_weight,targets=y,sparse_design=design,random_stream=random_state)
  end subroutine
  subroutine forest_regressor_fit_csc_single(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_regressor_fit_csc_multi(self,x,reshape(y,[size(y),1]),sample_weight,random_state=random_state)
  end subroutine
  subroutine forest_regressor_fit_csr_single(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_regressor_fit_csc_single(self,csc_from_csr(x),y,sample_weight,random_state=random_state)
  end subroutine
  subroutine forest_regressor_fit_csr_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(random_forest_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call forest_regressor_fit_csc_multi(self,csc_from_csr(x),y,sample_weight,random_state=random_state)
  end subroutine

end module
