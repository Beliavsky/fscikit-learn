! Missing-data CART/ExtraTree splitting follows sklearn tree/_splitter.pyx,
! _partitioner.pyx, _criterion.pyx and _utils.pyx (retained BSD-3-Clause notice).
! Original typed validation, owned storage and quiet NaN comparisons are MIT.
module sklearn_tree
  use sklearn_tree_features,only:feature_count_control,sample_count_control
  use sklearn_class_weight,only:class_weight_map,compute_sample_weight
  use sklearn_libsvm_sparse,only:svm_sorted
  use sklearn_csc,only:csc_matrix,csc_from_csr
  use sklearn_sparse, only: csr_matrix
  use sklearn_tree_pruning, only: tree_pruning_path,weakest_link_pruning
  use sklearn_tree_median, only: tree_median_queue
  use sklearn_label_binarization,only:label_set
  use sklearn_legacy_rng, only: legacy_random_state
  use sklearn_ieee_math, only: ieee_difference,ieee_product,ieee_quotient,ieee_total,ieee_mean,ieee_argmax
  use, intrinsic :: iso_fortran_env, only: int64,real32
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_negative_inf, &
    ieee_positive_inf
  use sklearn_common
  use sklearn_metrics, only: accuracy_score,r2_score
  implicit none
  private
  public :: clone_tree_regression
  public :: fit_isolation_tree
  interface fit_isolation_tree
    module procedure fit_isolation_tree_dense,fit_isolation_tree_csc
  end interface
  public :: fit_boosting_tree
  public :: fit_forest_tree,check_tree_queries,prepare_tree_queries,prepare_tree_training_csc
  interface check_tree_queries
    module procedure check_tree_queries_dense,check_tree_queries_csr
  end interface
  interface fit_forest_tree
    module procedure fit_forest_classifier,fit_forest_regressor,fit_forest_classifier_csc,fit_forest_regressor_csc
  end interface
  public :: tree_pruning_path
  public :: decision_tree_classifier,decision_tree_regressor,extra_tree_classifier,extra_tree_regressor
  public :: tree_probability
  type::tree_probability
    real(dp),allocatable::values(:,:)
  end type
  type :: tree_node
    integer :: left=0,right=0,feature=0,n_samples=0,depth=0
    logical :: missing_go_left=.false.
    real(dp) :: weighted_n_samples=0,threshold=0,impurity=0,value=0
    real(dp), allocatable :: probability(:),values(:)
  end type
  ! sklearn tree/_classes.py maps max_depth=None to np.iinfo(np.int32).max.
  integer,parameter,public::unlimited_tree_depth=huge(0)
  type :: tree_storage
    integer :: max_depth=unlimited_tree_depth,min_samples_split=2,min_samples_leaf=1,max_features=0,max_leaf_nodes=0
    integer :: random_state=0,node_count_=0,n_features_in_=0,n_outputs_=1
    logical :: random_thresholds=.false.
    logical, private :: weighted_fit_=.false.
    type(feature_count_control),private::feature_control_
    type(sample_count_control),private::leaf_control_,split_control_
    integer :: max_features_=0
    real(dp) :: min_impurity_decrease=0,ccp_alpha=0,min_weight_fraction_leaf=0
    integer, allocatable :: monotonic_cst(:)
    real(dp), allocatable :: feature_importances_(:)
    type(tree_node), allocatable :: nodes_(:)
  contains
    procedure,private::leaf_integer=>tree_leaf_integer,leaf_real=>tree_leaf_real
    procedure,private::split_integer=>tree_split_integer,split_real=>tree_split_real
    generic::set_min_samples_leaf=>leaf_integer,leaf_real
    generic::set_min_samples_split=>split_integer,split_real
    procedure,private::features_integer=>tree_features_integer,features_real=>tree_features_real
    procedure,private::features_name=>tree_features_name
    generic::set_max_features=>features_integer,features_real,features_name
    procedure,private :: decision_path_dense=>tree_decision_path,decision_path_sparse=>tree_decision_path_csr
    generic :: decision_path=>decision_path_dense,decision_path_sparse
    procedure,private :: apply_dense=>tree_apply,apply_sparse=>tree_apply_csr
    generic :: apply=>apply_dense,apply_sparse
    procedure :: get_depth=>tree_depth
    procedure :: get_n_leaves=>tree_leaves
  end type
  type, extends(tree_storage) :: decision_tree_classifier
    character(16) :: criterion='gini'
    character(20) :: class_weight='none'
    type(class_weight_map),allocatable::class_weight_values,class_weight_values_multi(:)
    integer, allocatable :: classes_(:)
    type(label_set),allocatable::classes_multi_(:)
    integer,allocatable::n_classes_(:)
    integer,allocatable,private::class_offsets_(:)
  contains
    procedure,private::pruning_single=>classifier_pruning_path,pruning_multi=>classifier_pruning_multi
    procedure,private :: pruning_csr_single=>classifier_pruning_csr_single
    procedure,private :: pruning_csr_multi=>classifier_pruning_csr_multi
    procedure,private :: pruning_csc_single=>classifier_pruning_csc_single
    procedure,private :: pruning_csc_multi=>classifier_pruning_csc_multi
    generic::cost_complexity_pruning_path=>pruning_single,pruning_multi,pruning_csr_single,pruning_csr_multi,pruning_csc_single,pruning_csc_multi
    procedure,private::fit_single=>classifier_fit,fit_multi=>classifier_fit_multi
    procedure,private :: fit_csr_single=>classifier_fit_csr_single
    procedure,private :: fit_csr_multi=>classifier_fit_csr_multi
    procedure,private :: fit_csc_single=>classifier_fit_csc_single
    procedure,private :: fit_csc_multi=>classifier_fit_csc_multi
    generic::fit=>fit_single,fit_multi,fit_csr_single,fit_csr_multi,fit_csc_single,fit_csc_multi
    procedure,private :: predict_proba_dense=>classifier_proba,predict_proba_sparse=>classifier_proba_csr
    generic :: predict_proba=>predict_proba_dense,predict_proba_sparse
    procedure,private :: predict_proba_multi_dense=>classifier_proba_multi,predict_proba_multi_sparse=>classifier_proba_multi_csr
    generic :: predict_proba_multi=>predict_proba_multi_dense,predict_proba_multi_sparse
    procedure,private :: log_proba_dense=>classifier_log_proba,log_proba_sparse=>classifier_log_proba_csr
    generic :: predict_log_proba=>log_proba_dense,log_proba_sparse
    procedure,private :: log_proba_multi_dense=>classifier_log_proba_multi,log_proba_multi_sparse=>classifier_log_proba_multi_csr
    generic :: predict_log_proba_multi=>log_proba_multi_dense,log_proba_multi_sparse
    procedure,private :: predict_dense=>classifier_predict,predict_sparse=>classifier_predict_csr
    generic :: predict=>predict_dense,predict_sparse
    procedure,private :: predict_multi_dense=>classifier_predict_multi,predict_multi_sparse=>classifier_predict_multi_csr
    generic :: predict_multi=>predict_multi_dense,predict_multi_sparse
    procedure,private::score_single=>classifier_score,score_multi=>classifier_score_multi
    procedure,private :: score_sparse=>classifier_score_csr,score_sparse_multi=>classifier_score_multi_csr
    generic :: score=>score_single,score_multi,score_sparse,score_sparse_multi
  end type
  type, extends(tree_storage) :: decision_tree_regressor
    character(16) :: criterion='squared_error'
  contains
    procedure,private::rng_dv=>regressor_fit_with_rng,rng_dm=>regressor_fit_multi_with_rng
    procedure,private::rng_sv=>regressor_fit_csr_single_with_rng,rng_sm=>regressor_fit_csr_multi_with_rng
    procedure,private::rng_cv=>regressor_fit_csc_single_with_rng,rng_cm=>regressor_fit_csc_multi_with_rng
    generic::fit_with_rng=>rng_dv,rng_dm,rng_sv,rng_sm,rng_cv,rng_cm
    procedure,private :: pruning_single=>regressor_pruning_path,pruning_multi=>regressor_pruning_multi
    procedure,private :: pruning_csr_single=>regressor_pruning_csr_single
    procedure,private :: pruning_csr_multi=>regressor_pruning_csr_multi
    procedure,private :: pruning_csc_single=>regressor_pruning_csc_single
    procedure,private :: pruning_csc_multi=>regressor_pruning_csc_multi
    generic :: cost_complexity_pruning_path=>pruning_single,pruning_multi,pruning_csr_single,pruning_csr_multi,pruning_csc_single,pruning_csc_multi
    procedure,private :: fit_single=>regressor_fit,fit_multi=>regressor_fit_multi
    procedure,private :: fit_csr_single=>regressor_fit_csr_single
    procedure,private :: fit_csr_multi=>regressor_fit_csr_multi
    procedure,private :: fit_csc_single=>regressor_fit_csc_single
    procedure,private :: fit_csc_multi=>regressor_fit_csc_multi
    generic :: fit=>fit_single,fit_multi,fit_csr_single,fit_csr_multi,fit_csc_single,fit_csc_multi
    procedure,private :: predict_dense=>regressor_predict,predict_sparse=>regressor_predict_csr
    generic :: predict=>predict_dense,predict_sparse
    procedure,private :: predict_multi_dense=>regressor_predict_multi,predict_multi_sparse=>regressor_predict_multi_csr
    generic :: predict_multi=>predict_multi_dense,predict_multi_sparse
    procedure,private :: score_single=>regressor_score,score_multi=>regressor_score_multi
    procedure,private :: score_sparse=>regressor_score_csr,score_sparse_multi=>regressor_score_multi_csr
    generic :: score=>score_single,score_multi,score_sparse,score_sparse_multi
  end type
  type, extends(decision_tree_classifier) :: extra_tree_classifier
  contains
    procedure,private::fit_single=>extra_classifier_fit,fit_multi=>extra_classifier_fit_multi
  end type
  type, extends(decision_tree_regressor) :: extra_tree_regressor
  contains
    procedure,private :: fit_single=>extra_regressor_fit,fit_multi=>extra_regressor_fit_multi
  end type

contains
  subroutine clone_tree_regression(prototype,model)
    class(decision_tree_regressor),intent(in)::prototype
    class(*),allocatable,intent(out)::model
    select type(prototype)
    type is(extra_tree_regressor);allocate(model,source=extra_tree_regressor())
    type is(decision_tree_regressor);allocate(model,source=decision_tree_regressor())
    class default;call require(.false.,'unsupported tree regression clone type')
    end select
    select type(target=>model)
    class is(decision_tree_regressor)
      target%criterion=prototype%criterion
      target%max_depth=prototype%max_depth;target%min_samples_split=prototype%min_samples_split
      target%min_samples_leaf=prototype%min_samples_leaf;target%max_features=prototype%max_features
      target%max_leaf_nodes=prototype%max_leaf_nodes;target%random_state=prototype%random_state
      target%random_thresholds=prototype%random_thresholds
      target%min_impurity_decrease=prototype%min_impurity_decrease;target%ccp_alpha=prototype%ccp_alpha
      target%min_weight_fraction_leaf=prototype%min_weight_fraction_leaf
      target%feature_control_=prototype%feature_control_;target%leaf_control_=prototype%leaf_control_
      target%split_control_=prototype%split_control_
      if(allocated(prototype%monotonic_cst))target%monotonic_cst=prototype%monotonic_cst
    end select
  end subroutine
  logical function tree_less_equal(a,b)result(value)
    real(dp),intent(in)::a,b
    value=.false.
    if(ieee_is_nan(a).or.ieee_is_nan(b))return
    value=a<=b
  end function
  subroutine check_tree_training(self,x,n,criterion,forest_input)
    class(tree_storage),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::n
    character(*),intent(in)::criterion
    logical,optional,intent(in)::forest_input
    integer::i,j
    logical::allow_constrained_missing
    allow_constrained_missing=.false.;if(present(forest_input))allow_constrained_missing=forest_input
    call require(size(x,1)>0.and.size(x,2)>0,'X must be nonempty')
    call require(size(x,1)==n,'X and y sample counts differ')
    call require(all(ieee_is_finite(x).or.ieee_is_nan(x)),'tree training features contain infinity')
    if(allocated(self%monotonic_cst).and..not.allow_constrained_missing) &
      call require(all(ieee_is_finite(x)),'monotonic trees reject missing training features')
    if(criterion=='absolute_error') &
      call require(all(ieee_is_finite(x)),'this tree splitter or criterion rejects missing training features')
    do j=1,size(x,2)
      do i=1,size(x,1)
        if(ieee_is_nan(x(i,j)))cycle
        call require(abs(x(i,j))<=real(huge(0._real32),dp),'tree training features exceed float32 range')
      end do
    end do
  end subroutine
  subroutine tree_leaf_integer(self,value)
    class(tree_storage),intent(inout)::self
    integer,intent(in)::value
    self%min_samples_leaf=value;call self%leaf_control_%reset()
  end subroutine
  subroutine tree_leaf_real(self,value)
    class(tree_storage),intent(inout)::self
    real(dp),intent(in)::value
    self%min_samples_leaf=0;call self%leaf_control_%set(value)
  end subroutine
  subroutine tree_split_integer(self,value)
    class(tree_storage),intent(inout)::self
    integer,intent(in)::value
    self%min_samples_split=value;call self%split_control_%reset()
  end subroutine
  subroutine tree_split_real(self,value)
    class(tree_storage),intent(inout)::self
    real(dp),intent(in)::value
    self%min_samples_split=0;call self%split_control_%set(value)
  end subroutine
  subroutine tree_features_integer(self,value)
    class(tree_storage),intent(inout)::self
    integer,intent(in)::value
    self%max_features=value;call self%feature_control_%reset()
  end subroutine
  subroutine tree_features_real(self,value)
    class(tree_storage),intent(inout)::self
    real(dp),intent(in)::value
    self%max_features=0;call self%feature_control_%set(value)
  end subroutine
  subroutine tree_features_name(self,value)
    class(tree_storage),intent(inout)::self
    character(*),intent(in)::value
    self%max_features=0;call self%feature_control_%set(value)
  end subroutine
  recursive real(dp) function tree_numpy_sum(a) result(total)
    real(dp), intent(in) :: a(:)
    real(dp) :: partial(8),left,right
    integer :: n,i,j,whole,split
    n=size(a);total=-0._dp
    if(n<8) then
      do i=1,n
        total=ieee_difference(total,-a(i))
      end do
    else if(n<=128) then
      partial=a(:8);whole=n-mod(n,8)
      do i=9,whole,8
        do j=1,8
          partial(j)=ieee_difference(partial(j),-a(i+j-1))
        end do
      end do
      left=ieee_difference(ieee_difference(partial(1),-partial(2)),-ieee_difference(partial(3),-partial(4)))
      right=ieee_difference(ieee_difference(partial(5),-partial(6)),-ieee_difference(partial(7),-partial(8)))
      total=ieee_difference(left,-right)
      do i=whole+1,n
        total=ieee_difference(total,-a(i))
      end do
    else
      split=n/2;split=split-mod(split,8)
      total=ieee_difference(tree_numpy_sum(a(:split)),-tree_numpy_sum(a(split+1:)))
    end if
  end function
  ! Weighted/randomized splitter follows sklearn 1.6.1 tree/_splitter.pyx and _criterion.pyx.
  subroutine build_weighted_tree(self,x,y,classes,criterion,w,max_features,targets,class_targets,class_offsets,random_stream,check_input,forest_input,expanded_class_weight,sparse_design)
    type :: frontier_record
      integer :: node=0,first=0,last=0,pos=0,depth=0,known=0
      logical :: is_leaf=.true.
      real(dp) :: improvement=0,left_impurity=0,right_impurity=0
      real(dp) :: lower_bound=0,upper_bound=0,middle_value=0
    end type
    class(tree_storage), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:),w(:)
    integer, intent(in) :: classes(:)
    character(*), intent(in) :: criterion
    integer, intent(in), optional :: max_features
    real(dp),optional,intent(in)::targets(:,:)
    integer,optional,intent(in)::class_targets(:,:),class_offsets(:)
    type(legacy_random_state),optional,intent(inout)::random_stream
    logical,optional,intent(in)::check_input
    logical,optional,intent(in)::forest_input
    logical,optional,intent(in)::expanded_class_weight
    type(csc_matrix),optional,intent(in)::sparse_design
    integer,allocatable::sparse_index(:)
    logical::validate_features
    type(legacy_random_state) :: rng
    real(dp), allocatable :: z(:,:)
    integer, allocatable :: active(:),frontier_samples(:)
    integer :: all_features(size(x,2)),constants(size(x,2)),i,root,nf,nout,min_leaf,min_split,mask_column,capacity
    integer(int64) :: state
    real(dp) :: root_weight,min_weight,normalizer,contribution
    type(tree_median_queue),allocatable :: median_left(:),median_right(:)
    logical :: source_regression,work_splitter,positive_sum,negative_sum,positive_square,negative_square
    logical :: missing_features(size(x,2))
    integer :: monotonic(size(x,2))
    logical :: constrained
    logical :: validate_weights
    validate_features=.true.;if(present(check_input))validate_features=check_input
    if(validate_features.and..not.present(sparse_design))call check_tree_training(self,x,size(y),criterion,forest_input)
    ! Boosting uses sklearn Tree.fit(check_input=False), including gradients
    ! made non-finite by degenerate signed weights in preceding stages.
    if(.not.present(random_stream))then
      call check_x(reshape(y,[size(y),1]))
    end if
    nout=1
    if(present(targets))then
      call require(size(classes)==0,'joint targets require regression')
      call require(size(targets,1)==size(y).and.size(targets,2)>0,'invalid joint tree target shape')
      call check_x(targets);nout=size(targets,2)
    end if
    if(present(class_targets))then
      call require(.not.present(targets).and.present(class_offsets),'invalid joint classification parameters')
      call require(size(classes)>0.and.size(class_targets,1)==size(y),'invalid joint classification shape')
      nout=size(class_targets,2)
      call require(nout>0.and.size(class_offsets)==nout+1,'invalid joint class offsets')
    end if
    self%n_outputs_=nout
    constrained=allocated(self%monotonic_cst);monotonic=0
    if(constrained)then
      call require(nout==1,'monotonic trees reject multiple outputs')
      call require(size(self%monotonic_cst)==size(x,2),'tree monotonic_cst length mismatch')
      call require(all(self%monotonic_cst>=-1.and.self%monotonic_cst<=1),'tree monotonic_cst entries must be -1, 0 or 1')
      monotonic=self%monotonic_cst
      if(size(classes)>0)then
        call require(size(classes)<=2,'monotonic trees reject multiclass classification')
        monotonic=-monotonic
      end if
    end if
    if(size(classes)==0) then
      call require(any(criterion==[character(16)::'squared_error','friedman_mse','poisson','absolute_error']),'unknown regression tree criterion')
      if(criterion=='poisson') then
        if(present(targets))then
          call require(all(targets>=0),'Poisson tree targets must be nonnegative')
          call require(ieee_total(reshape(targets,[size(targets)]))>0,'Poisson tree target sum must be positive')
        else
          call require(all(y>=0),'Poisson tree targets must be nonnegative')
          call require(ieee_total(y)>0,'Poisson tree target sum must be positive')
        end if
      end if
    end if
    source_regression=size(classes)==0
    work_splitter=size(classes)>0.or.source_regression
    call require(size(w)==size(y),'tree sample weight length mismatch')
    validate_weights=.true.;if(present(expanded_class_weight))validate_weights=.not.expanded_class_weight
    if(validate_weights)call require(all(ieee_is_finite(w)),'tree sample weights must be finite')
    call require(size(y)<=huge(1)/2,'tree node capacity exceeds integer range')
    min_leaf=self%leaf_control_%resolve(self%min_samples_leaf,size(y),1,.false.)
    min_split=self%split_control_%resolve(self%min_samples_split,size(y),2,.true.)
    call require(self%max_depth>=0.and.min_split>=2.and.min_leaf>=1, &
      'invalid tree size controls')
    call require(self%max_leaf_nodes>=0.and.self%max_leaf_nodes/=1,'tree max_leaf_nodes must be zero or at least two')
    call require(self%max_features>=0,'invalid tree max_features')
    call require(ieee_is_finite(self%min_impurity_decrease),'tree impurity decrease must be finite')
    call require(self%min_impurity_decrease>=0,'negative impurity decrease')
    call require(ieee_is_finite(self%min_weight_fraction_leaf),'tree minimum weighted leaf fraction must be finite')
    call require(self%min_weight_fraction_leaf>=0.and.self%min_weight_fraction_leaf<=.5_dp, &
      'tree minimum weighted leaf fraction must be in [0,0.5]')
    call require(ieee_is_finite(self%ccp_alpha),'tree ccp_alpha must be finite')
    call require(self%ccp_alpha>=0,'tree ccp_alpha must be nonnegative')
    if(.not.present(random_stream))call require(self%random_state>=0,'weighted tree random_state must be nonnegative')
    nf=self%feature_control_%resolve(self%max_features,size(x,2),.false.)
    if(present(max_features)) nf=max_features
    self%max_features_=nf; self%weighted_fit_=.true.; self%n_features_in_=size(x,2); self%node_count_=0
    if(allocated(self%nodes_)) deallocate(self%nodes_)
    ! Source builders grow their node buffers and shrink to node_count on exit.
    ! Bound best-first's initial leaf budget by reachable binary-tree nodes.
    capacity=1
    if(self%max_leaf_nodes>0)capacity=int(min(2_int64*self%max_leaf_nodes-1,2_int64*size(y)-1))
    allocate(self%nodes_(capacity)); self%feature_importances_=spread(0._dp,1,size(x,2))
    if(present(sparse_design))then
      allocate(sparse_index(size(y)));sparse_index=0
    else
      z=real(real(x,real32),dp)
    end if
    active=pack([(i,i=1,size(y))],tree_weight_active(w))
    ! sklearn 1.6.1 _any_isnan_axis0 stops at the first newly marked
    ! missing feature in each row. Preserve this version-specific mask.
    missing_features=.false.
    if(validate_features.and..not.present(sparse_design))then
    do i=1,size(z,1)
      do mask_column=1,size(z,2)
        if(missing_features(mask_column))cycle
        if(ieee_is_nan(training_value(i,mask_column)))then
          missing_features(mask_column)=.true.;exit
        end if
      end do
    end do
    end if
    root_weight=ieee_total(w); min_weight=ieee_product(self%min_weight_fraction_leaf,tree_numpy_sum(w))
    all_features=[(i,i=1,size(x,2))]; constants=0
    if(present(random_stream))then
      state=int(random_stream%integer_index(2147483647)-1,int64)
    else
      call rng%seed(self%random_state);state=int(rng%integer_index(2147483647)-1,int64)
    end if
    if(present(random_stream))then
      if(any(.not.ieee_is_finite(y(active))))then
        self%node_count_=1
        self%nodes_(1)%n_samples=size(active);self%nodes_(1)%weighted_n_samples=root_weight
        self%nodes_(1)%value=ieee_value(0._dp,ieee_quiet_nan)
        self%nodes_(1)%impurity=self%nodes_(1)%value
        positive_sum=.false.;negative_sum=.false.;positive_square=.false.;negative_square=.false.
        if(.not.any(ieee_is_nan(y(active))))then
          do i=1,size(active)
            if(ieee_is_finite(y(active(i))))cycle
            if((y(active(i))>0).eqv.(w(active(i))>0))then
              positive_sum=.true.
            else
              negative_sum=.true.
            end if
            if(w(active(i))>0)then
              positive_square=.true.
            else
              negative_square=.true.
            end if
          end do
          if(positive_sum.neqv.negative_sum)then
            if(positive_sum.eqv.(root_weight>=0))then
              self%nodes_(1)%value=ieee_value(0._dp,ieee_positive_inf)
            else
              self%nodes_(1)%value=ieee_value(0._dp,ieee_negative_inf)
            end if
            if(positive_square.neqv.negative_square)then
              if((positive_square.and.root_weight<0).or.(negative_square.and.root_weight>0)) &
                self%nodes_(1)%impurity=ieee_value(0._dp,ieee_negative_inf)
            end if
          end if
        end if
        self%nodes_(1)%values=[self%nodes_(1)%value]
        call resize_tree_nodes(self,self%node_count_)
        return
      end if
    end if
    ! MAE keeps its initialized queue storage across every node reset.
    if(criterion=='absolute_error') then
      allocate(median_left(nout),median_right(nout))
      do i=1,nout
        call median_left(i)%init(size(y));call median_right(i)%init(size(y))
      end do
    end if
    if(self%max_leaf_nodes==0) then
      frontier_samples=active;call grow_depth_first()
    else
      frontier_samples=active;call grow_best_first()
    end if
    if(self%ccp_alpha/=0) call prune_fitted_tree(self)
    do i=1,self%node_count_
      associate(node=>self%nodes_(i))
        if(node%left==0) cycle
        contribution=ieee_product(node%weighted_n_samples,node%impurity)
        contribution=ieee_difference(contribution, &
          ieee_product(self%nodes_(node%left)%weighted_n_samples,self%nodes_(node%left)%impurity))
        contribution=ieee_difference(contribution, &
          ieee_product(self%nodes_(node%right)%weighted_n_samples,self%nodes_(node%right)%impurity))
        self%feature_importances_(node%feature)=ieee_difference(self%feature_importances_(node%feature),-contribution)
      end associate
    end do
    do i=1,size(self%feature_importances_)
      self%feature_importances_(i)=ieee_quotient(self%feature_importances_(i),root_weight)
    end do
    normalizer=ieee_total(self%feature_importances_)
    if(.not.ieee_is_nan(normalizer)) then
      if(normalizer>0) then
        do i=1,size(self%feature_importances_)
          self%feature_importances_(i)=ieee_quotient(self%feature_importances_(i),normalizer)
        end do
      end if
    end if
    call resize_tree_nodes(self,self%node_count_)
contains

    elemental real(dp) function training_value(row,feature)result(value)
      integer,intent(in)::row,feature
      integer::first,last,middle
      if(.not.present(sparse_design))then
        value=z(row,feature);return
      end if
      value=0;first=sparse_design%indptr(feature);last=sparse_design%indptr(feature+1)-1
      do while(first<=last)
        middle=first+(last-first)/2
        if(sparse_design%indices(middle)==row)then
          value=sparse_design%data(middle);return
        else if(sparse_design%indices(middle)<row)then
          first=middle+1
        else
          last=middle-1
        end if
      end do
    end function
    subroutine sparse_swap(ids,values,a,b)
      integer,intent(inout)::ids(:)
      real(dp),intent(inout)::values(:)
      integer,intent(in)::a,b
      real(dp)::value
      call swap(ids(a),ids(b));value=values(a);values(a)=values(b);values(b)=value
      sparse_index(ids(a))=a;sparse_index(ids(b))=b
    end subroutine
    subroutine sparse_extract(ids,values,feature,sort_values,negative_end,positive_start)
      integer,intent(inout)::ids(:)
      real(dp),intent(out)::values(:)
      integer,intent(in)::feature
      logical,intent(in)::sort_values
      integer,intent(out)::negative_end,positive_start
      integer::k,row,at,dummy
      real(dp)::value
      ! Source SparsePartitioner index-to-samples extraction; CSC is canonical.
      ! Its sorted-row binary-search extraction visits the same nonzero rows.
      negative_end=1;positive_start=size(ids)+1
      do k=sparse_design%indptr(feature),sparse_design%indptr(feature+1)-1
        row=sparse_design%indices(k);at=sparse_index(row)
        if(at<1.or.at>size(ids))cycle
        if(ids(at)/=row)cycle
        value=sparse_design%data(k)
        if(value>0)then
          positive_start=positive_start-1;values(positive_start)=value
          dummy=ids(positive_start);ids(positive_start)=row;ids(at)=dummy
          sparse_index(row)=positive_start;sparse_index(dummy)=at
        else if(value<0)then
          values(negative_end)=value
          dummy=ids(negative_end);ids(negative_end)=row;ids(at)=dummy
          sparse_index(row)=negative_end;sparse_index(dummy)=at
          negative_end=negative_end+1
        end if
      end do
      ! Interior zeros need not be sorted, preserving their source row order.
      if(negative_end<positive_start)then
        values(negative_end)=0;values(positive_start-1)=0
      end if
      if(sort_values)then
        call sample_sort(values(:negative_end-1),ids(:negative_end-1))
        call sample_sort(values(positive_start:),ids(positive_start:))
        do at=1,negative_end-1;sparse_index(ids(at))=at;end do
        do at=positive_start,size(ids);sparse_index(ids(at))=at;end do
      end if
    end subroutine
    integer function sparse_partition(ids,values,threshold,negative_end,positive_start)result(cut)
      integer,intent(inout)::ids(:)
      real(dp),intent(inout)::values(:)
      real(dp),intent(in)::threshold
      integer,intent(in)::negative_end,positive_start
      integer::at,last
      cut=positive_start-1
      if(threshold==0)return
      if(threshold<0)then
        at=1;last=negative_end
      else
        at=positive_start;last=size(ids)+1
      end if
      do while(at<last)
        if(values(at)<=threshold)then
          at=at+1
        else
          last=last-1;call sparse_swap(ids,values,at,last)
        end if
      end do
      cut=last-1
    end function
  elemental logical function tree_weight_active(w)result(active)
    real(dp),intent(in)::w
    active=.true.
    if(.not.ieee_is_nan(w))active=w/=0
  end function
    integer function classification_bin(i,k)result(index)
      integer,intent(in)::i,k
      if(nout==1)then
        index=label_index(classes,int(y(i)))
      else
        index=class_offsets(k)-1+label_index(classes(class_offsets(k):class_offsets(k+1)-1),class_targets(i,k))
      end if
    end function
    real(dp) function target_value(i,k)result(value)
      integer,intent(in)::i,k
      value=y(i)
      if(present(targets))value=targets(i,k)
    end function
    integer function next_random() result(value)
      if(state==0) state=1
      state=iand(ieor(state,ishft(state,13)),4294967295_int64)
      state=ieor(state,ishft(state,-17))
      state=iand(ieor(state,ishft(state,5)),4294967295_int64)
      value=int(iand(state,2147483647_int64))
    end function
    subroutine swap(a,b)
      integer, intent(inout) :: a,b
      integer :: temporary
      temporary=a; a=b; b=temporary
    end subroutine
    logical function less(a,b) result(value)
      real(dp), intent(in) :: a,b
      value=.false.
      if(ieee_is_nan(a).or.ieee_is_nan(b)) return
      value=a<b
    end function
    subroutine moments(ids,mass,sums,squares)
      integer, intent(in) :: ids(:)
      real(dp), intent(out) :: mass,sums(:),squares
      real(dp) :: wy
      integer :: a,c,idx,k
      mass=0; sums=0; squares=0
      do a=1,size(ids)
        idx=ids(a); mass=ieee_difference(mass,-w(idx))
        if(size(classes)==0) then
          do k=1,nout
            wy=ieee_product(w(idx),target_value(idx,k)); sums(k)=ieee_difference(sums(k),-wy)
            squares=ieee_difference(squares,-ieee_product(wy,target_value(idx,k)))
          end do
        else
          if(nout==1)then
            do c=1,size(classes)
              if(y(idx)==real(classes(c),dp)) sums(c)=ieee_difference(sums(c),-w(idx))
            end do
          else
            do k=1,nout
              c=class_offsets(k)-1+label_index(classes(class_offsets(k):class_offsets(k+1)-1),class_targets(idx,k))
              sums(c)=ieee_difference(sums(c),-w(idx))
            end do
          end if
        end if
      end do
    end subroutine
    real(dp) function tree_log(x) result(value)
      real(dp), intent(in) :: x
      value=ieee_value(0._dp,ieee_quiet_nan)
      if(ieee_is_nan(x)) return
      if(x==0) then
        value=ieee_value(0._dp,ieee_negative_inf)
      else if(x>0) then
        value=log(x)
      end if
    end function
    real(dp) function regression_squares(ids) result(value)
      integer, intent(in) :: ids(:)
      integer :: i,index_,k
      value=0
      do i=1,size(ids)
        index_=ids(i)
        do k=1,nout
          value=ieee_difference(value,-ieee_product(ieee_product(w(index_),target_value(index_,k)),target_value(index_,k)))
        end do
      end do
    end function
    real(dp) function impurity(mass,sums,squares,ids) result(value)
      real(dp), intent(in) :: mass,sums(:),squares
      integer, optional, intent(in) :: ids(:)
      real(dp) :: probability,term,total,ratio
      integer :: c,i,index_,k
      if(size(classes)==0) then
        if(criterion=='poisson') then
          value=ieee_value(0._dp,ieee_positive_inf)
          total=0
          do k=1,nout
            if(.not.ieee_is_nan(sums(k))) then
              if(sums(k)<=10*epsilon(1._dp)) return
            end if
            probability=ieee_quotient(sums(k),mass)
            do i=1,size(ids)
              index_=ids(i);ratio=ieee_quotient(target_value(index_,k),probability)
              term=0
              if(ieee_is_nan(ratio).or.target_value(index_,k)/=0) term=ieee_product(target_value(index_,k),tree_log(ratio))
              total=ieee_difference(total,-ieee_product(w(index_),term))
            end do
          end do
          value=ieee_quotient(total,ieee_product(mass,real(nout,dp)));return
        end if
        value=ieee_quotient(squares,mass)
        do k=1,nout
          probability=ieee_quotient(sums(k),mass)
          value=ieee_difference(value,ieee_product(probability,probability))
        end do
        if(nout>1)value=ieee_quotient(value,real(nout,dp))
      else if(criterion=='gini') then
        if(nout>1)then
          value=0
          do k=1,nout
            total=0
            do c=class_offsets(k),class_offsets(k+1)-1
              total=ieee_difference(total,-ieee_product(sums(c),sums(c)))
            end do
            value=ieee_difference(value,-ieee_difference(1._dp,ieee_quotient(total,ieee_product(mass,mass))))
          end do
          value=ieee_quotient(value,real(nout,dp));return
        end if
        total=0
        do c=1,size(classes)
          total=ieee_difference(total,-ieee_product(sums(c),sums(c)))
        end do
        value=ieee_difference(1._dp,ieee_quotient(total,ieee_product(mass,mass)))
      else
        value=0
        do c=1,size(classes)
          if(ieee_is_nan(sums(c))) cycle
          if(sums(c)<=0) cycle
          probability=ieee_quotient(sums(c),mass)
          term=ieee_value(0._dp,ieee_quiet_nan)
          if(.not.ieee_is_nan(probability)) then
            if(probability>0) term=ieee_product(probability,log(probability)/log(2._dp))
          end if
          value=ieee_difference(value,term)
        end do
        if(nout>1)value=ieee_quotient(value,real(nout,dp))
      end if
    end function
    subroutine sort_swap(values,ids,a,b)
      real(dp), intent(inout) :: values(:)
      integer, intent(inout) :: ids(:)
      integer, intent(in) :: a,b
      real(dp) :: value
      integer :: index
      value=values(a);values(a)=values(b);values(b)=value
      index=ids(a);ids(a)=ids(b);ids(b)=index
    end subroutine
    subroutine sift(values,ids,base,start,finish)
      real(dp), intent(inout) :: values(:)
      integer, intent(inout) :: ids(:)
      integer, intent(in) :: base,start,finish
      integer :: root,child,largest
      root=start
      do
        child=2*root+1;largest=root
        if(child<finish) then
          if(less(values(base+largest),values(base+child))) largest=child
        end if
        if(child+1<finish) then
          if(less(values(base+largest),values(base+child+1))) largest=child+1
        end if
        if(largest==root) exit
        call sort_swap(values,ids,base+root,base+largest);root=largest
      end do
    end subroutine
    subroutine heap_sort(values,ids,base,n)
      real(dp), intent(inout) :: values(:)
      integer, intent(inout) :: ids(:)
      integer, intent(in) :: base,n
      integer :: start,finish
      start=(n-2)/2
      do
        call sift(values,ids,base,start,n)
        if(start==0) exit
        start=start-1
      end do
      finish=n-1
      do while(finish>0)
        call sort_swap(values,ids,base,base+finish)
        call sift(values,ids,base,0,finish);finish=finish-1
      end do
    end subroutine
    recursive subroutine intro_sort(values,ids,first,length,maximum_depth)
      real(dp), intent(inout) :: values(:)
      integer, intent(inout) :: ids(:)
      integer, intent(in) :: first,length,maximum_depth
      real(dp) :: a,b,c,pivot
      integer :: n,base,depth,i,left,right
      n=length;base=first;depth=maximum_depth
      do while(n>1)
        if(depth<=0) then
          call heap_sort(values,ids,base,n);return
        end if
        depth=depth-1;a=values(base);b=values(base+n/2);c=values(base+n-1)
        if(less(a,b)) then
          if(less(b,c)) then
            pivot=b
          else if(less(a,c)) then
            pivot=c
          else
            pivot=a
          end if
        else if(less(b,c)) then
          if(less(a,c)) then
            pivot=a
          else
            pivot=c
          end if
        else
          pivot=b
        end if
        i=0;left=0;right=n
        do while(i<right)
          if(less(values(base+i),pivot)) then
            call sort_swap(values,ids,base+i,base+left);i=i+1;left=left+1
          else if(less(pivot,values(base+i))) then
            right=right-1;call sort_swap(values,ids,base+i,base+right)
          else
            i=i+1
          end if
        end do
        call intro_sort(values,ids,base,left,depth);base=base+right;n=n-right
      end do
    end subroutine
    subroutine sample_sort(values,ids)
      real(dp), intent(inout) :: values(:)
      integer, intent(inout) :: ids(:)
      integer :: remaining,depth
      remaining=size(ids);depth=0
      do while(remaining>1)
        remaining=remaining/2;depth=depth+1
      end do
      call intro_sort(values,ids,1,size(ids),2*depth)
    end subroutine
    subroutine classification_update(ids,cut,pos,mass,sums,wl,sl,wr,sr)
      integer, intent(in) :: ids(:),cut
      integer, intent(inout) :: pos
      real(dp), intent(in) :: mass,sums(:)
      real(dp), intent(inout) :: wl,sl(:)
      real(dp), intent(out) :: wr,sr(:)
      integer :: j,c,index,k
      if(cut-pos<=size(ids)-cut) then
        do j=pos+1,cut
          index=ids(j)
          if(size(classes)==0) then
            do k=1,nout
              sl(k)=ieee_difference(sl(k),-ieee_product(w(index),target_value(index,k)))
            end do
          else
            do k=1,nout
              c=classification_bin(index,k);sl(c)=ieee_difference(sl(c),-w(index))
            end do
          end if
          wl=ieee_difference(wl,-w(index))
        end do
      else
        sl=sums;wl=mass
        do j=size(ids),cut+1,-1
          index=ids(j)
          if(size(classes)==0) then
            do k=1,nout
              sl(k)=ieee_difference(sl(k),ieee_product(w(index),target_value(index,k)))
            end do
          else
            do k=1,nout
              c=classification_bin(index,k);sl(c)=ieee_difference(sl(c),w(index))
            end do
          end if
          wl=ieee_difference(wl,w(index))
        end do
      end if
      wr=ieee_difference(mass,wl)
      do c=1,size(sums)
        sr(c)=ieee_difference(sums(c),sl(c))
      end do
      pos=cut
    end subroutine
    subroutine missing_update(ids,cut,pos,mass,sums,n_missing,missing_mass,missing_sums,go_left,wl,sl,wr,sr)
      integer,intent(in)::ids(:),cut,n_missing
      integer,intent(inout)::pos
      real(dp),intent(in)::mass,sums(:),missing_mass,missing_sums(:)
      logical,intent(in)::go_left
      real(dp),intent(inout)::wl,sl(:)
      real(dp),intent(out)::wr,sr(:)
      integer::j,index,k,c,non_missing
      non_missing=size(ids)-n_missing
      if(cut-pos<=non_missing-cut)then
        do j=pos+1,cut
          index=ids(j)
          if(size(classes)==0)then
            do k=1,nout
              sl(k)=ieee_difference(sl(k),-ieee_product(w(index),target_value(index,k)))
            end do
          else
            do k=1,nout
              c=classification_bin(index,k);sl(c)=ieee_difference(sl(c),-w(index))
            end do
          end if
          wl=ieee_difference(wl,-w(index))
        end do
      else
        sl=sums;wl=mass
        if(.not.go_left)then
          wl=ieee_difference(wl,missing_mass)
          do c=1,size(sums);sl(c)=ieee_difference(sl(c),missing_sums(c));end do
        end if
        do j=non_missing,cut+1,-1
          index=ids(j)
          if(size(classes)==0)then
            do k=1,nout
              sl(k)=ieee_difference(sl(k),ieee_product(w(index),target_value(index,k)))
            end do
          else
            do k=1,nout
              c=classification_bin(index,k);sl(c)=ieee_difference(sl(c),w(index))
            end do
          end if
          wl=ieee_difference(wl,w(index))
        end do
      end if
      wr=ieee_difference(mass,wl)
      do c=1,size(sums);sr(c)=ieee_difference(sums(c),sl(c));end do
      pos=cut
    end subroutine
    real(dp)function missing_squares(ids,cut,n_missing,go_left)result(value)
      integer,intent(in)::ids(:),cut,n_missing
      logical,intent(in)::go_left
      integer::i,k,index
      value=regression_squares(ids(:cut))
      if(go_left)then
        do i=size(ids)-n_missing+1,size(ids)
          index=ids(i)
          do k=1,nout
            value=ieee_difference(value,-ieee_product(ieee_product(w(index),target_value(index,k)),target_value(index,k)))
          end do
        end do
      end if
    end function
    subroutine sort_missing_feature(ids,values,feature,n_missing,sort_values,low,high)
      integer,intent(inout)::ids(:)
      real(dp),intent(out)::values(:)
      integer,intent(in)::feature
      integer,intent(out)::n_missing
      logical,intent(in)::sort_values
      real(dp),intent(out)::low,high
      integer::at,last
      low=ieee_value(0._dp,ieee_positive_inf);high=ieee_value(0._dp,ieee_negative_inf)
      at=1;last=size(ids);n_missing=0
      do while(at<=last)
        if(ieee_is_nan(training_value(ids(last),feature)))then
          n_missing=n_missing+1;last=last-1;cycle
        end if
        if(ieee_is_nan(training_value(ids(at),feature)))then
          call swap(ids(at),ids(last));n_missing=n_missing+1;last=last-1
        end if
        values(at)=training_value(ids(at),feature)
        if(less(values(at),low))then
          low=values(at)
        else if(less(high,values(at)))then
          high=values(at)
        end if
        at=at+1
      end do
      if(sort_values)call sample_sort(values(:size(ids)-n_missing),ids(:size(ids)-n_missing))
    end subroutine
    subroutine partition_missing_final(ids,feature,threshold,n_missing)
      integer,intent(inout)::ids(:)
      integer,intent(in)::feature,n_missing
      real(dp),intent(in)::threshold
      integer::at,last,partition_end
      real(dp)::value
      at=1;last=size(ids);partition_end=last-n_missing
      do while(at<partition_end)
        if(ieee_is_nan(training_value(ids(last),feature)))then
          last=last-1;cycle
        end if
        value=training_value(ids(at),feature)
        if(ieee_is_nan(value))then
          call swap(ids(at),ids(last));last=last-1;value=training_value(ids(at),feature)
        end if
        if(tree_less_equal(value,threshold))then
          at=at+1
        else
          call swap(ids(at),ids(partition_end));partition_end=partition_end-1
        end if
      end do
    end subroutine
    subroutine median_reset(left,right,reverse)
      type(tree_median_queue), intent(inout) :: left,right
      logical, intent(in) :: reverse
      real(dp) :: value,weight
      if(reverse) then
        do while(right%count()>0)
          call right%pop(value,weight);call left%push(value,weight)
        end do
      else
        do while(left%count()>0)
          call left%pop(value,weight);call right%push(value,weight)
        end do
      end if
    end subroutine
    subroutine median_update(ids,cut,pos,mass,wl,wr,left,right)
      integer, intent(in) :: ids(:),cut
      integer, intent(inout) :: pos
      real(dp), intent(in) :: mass
      real(dp), intent(inout) :: wl
      real(dp), intent(out) :: wr
      type(tree_median_queue), intent(inout) :: left(:),right(:)
      integer :: j,index_,k
      if(cut-pos<=size(ids)-cut) then
        do j=pos+1,cut
          index_=ids(j)
          do k=1,nout
            call right(k)%remove(target_value(index_,k),w(index_));call left(k)%push(target_value(index_,k),w(index_))
          end do
          wl=ieee_difference(wl,-w(index_))
        end do
      else
        do k=1,nout;call median_reset(left(k),right(k),.true.);end do
        wl=mass
        do j=size(ids),cut+1,-1
          index_=ids(j)
          do k=1,nout
            call left(k)%remove(target_value(index_,k),w(index_));call right(k)%push(target_value(index_,k),w(index_))
          end do
          wl=ieee_difference(wl,w(index_))
        end do
      end if
      wr=ieee_difference(mass,wl);pos=cut
    end subroutine
    real(dp) function absolute_impurity(ids,center,mass) result(value)
      integer, intent(in) :: ids(:)
      real(dp), intent(in) :: center(:),mass
      integer :: j,index_,k
      value=0
      do k=1,nout
        do j=1,size(ids)
          index_=ids(j)
          value=ieee_difference(value,-ieee_product(abs(ieee_difference(target_value(index_,k),center(k))),w(index_)))
        end do
      end do
      value=ieee_quotient(value,ieee_product(mass,real(nout,dp)))
    end function
    function medians(queues)result(values)
      type(tree_median_queue),intent(in)::queues(:)
      real(dp)::values(size(queues))
      integer::k
      do k=1,size(queues);values(k)=queues(k)%median();end do
    end function
    subroutine reset_medians()
      integer::k
      do k=1,nout;call median_reset(median_left(k),median_right(k),.false.);end do
    end subroutine
    real(dp)function joint_proxy(sl,sr,wl,wr)result(value)
      real(dp),intent(in)::sl(:),sr(:),wl,wr
      real(dp)::left,right,difference
      integer::k
      value=ieee_value(0._dp,ieee_negative_inf);left=0;right=0
      select case(criterion)
      case('friedman_mse')
        do k=1,nout
          left=ieee_difference(left,-sl(k));right=ieee_difference(right,-sr(k))
        end do
        difference=ieee_difference(ieee_product(wr,left),ieee_product(wl,right))
        value=ieee_quotient(ieee_product(difference,difference),ieee_product(wl,wr))
      case('poisson')
        do k=1,nout
          if(.not.ieee_is_nan(sl(k)))then
            if(sl(k)<=10*epsilon(1._dp))return
          end if
          if(.not.ieee_is_nan(sr(k)))then
            if(sr(k)<=10*epsilon(1._dp))return
          end if
          left=ieee_difference(left,ieee_product(sl(k),ieee_quotient(tree_log(ieee_quotient(sl(k),wl)),log(2._dp))))
          right=ieee_difference(right,ieee_product(sr(k),ieee_quotient(tree_log(ieee_quotient(sr(k),wr)),log(2._dp))))
        end do
        value=ieee_difference(-left,right)
      case default
        do k=1,nout
          left=ieee_difference(left,-ieee_product(sl(k),sl(k)))
          right=ieee_difference(right,-ieee_product(sr(k),sr(k)))
        end do
        value=ieee_difference(ieee_quotient(left,wl),-ieee_quotient(right,wr))
      end select
    end function
    subroutine partition_final(ids,feature,threshold)
      integer, intent(inout) :: ids(:)
      integer, intent(in) :: feature
      real(dp), intent(in) :: threshold
      integer :: at,last,negative_end,positive_start,cut
      real(dp),allocatable::values(:)
      if(present(sparse_design))then
        allocate(values(size(ids)))
        call sparse_extract(ids,values,feature,.false.,negative_end,positive_start)
        cut=sparse_partition(ids,values,threshold,negative_end,positive_start);return
      end if
      at=1;last=size(ids)
      do while(at<last)
        if(tree_less_equal(training_value(ids(at),feature),threshold)) then
          at=at+1
        else
          call swap(ids(at),ids(last));last=last-1
        end if
      end do
    end subroutine
    subroutine grow_depth_first()
      ! Source DepthFirstTreeBuilder uses an explicit work stack, not recursion.
      type :: depth_record
        integer :: first=0,last=0,depth=0,known=0,parent=0
        logical :: is_left=.false.
        real(dp) :: inherited=0,lower=0,upper=0
      end type
      type(depth_record),allocatable::stack(:)
      type(depth_record)::current
      type(frontier_record)::split
      integer,allocatable::ids(:)
      integer::used,node
      real(dp)::left_low,left_high,right_low,right_high
      allocate(stack(max(1,size(active))));used=1
      stack(1)%first=1;stack(1)%last=size(active)
      stack(1)%lower=ieee_value(0._dp,ieee_negative_inf);stack(1)%upper=ieee_value(0._dp,ieee_positive_inf)
      do while(used>0)
        current=stack(used);used=used-1
        ids=frontier_samples(current%first:current%last)
        node=grow(ids,current%depth,current%known,current%inherited,split,current%first,current%lower,current%upper)
        if(current%parent>0)then
          if(current%is_left)then
            self%nodes_(current%parent)%left=node
          else
            self%nodes_(current%parent)%right=node
          end if
        end if
        if(split%is_leaf)cycle
        call child_bounds(self%nodes_(node)%feature,split%lower_bound,split%upper_bound, &
          split%middle_value,left_low,left_high,right_low,right_high)
        used=used+1
        stack(used)=depth_record(split%pos,split%last,split%depth+1,split%known,node,.false.,split%right_impurity,right_low,right_high)
        used=used+1
        stack(used)=depth_record(split%first,split%pos-1,split%depth+1,split%known,node,.true.,split%left_impurity,left_low,left_high)
      end do
    end subroutine
    subroutine grow_best_first()
      type(frontier_record), allocatable :: heap(:)
      type(frontier_record) :: current,left_record,right_record
      integer :: used,budget,left_node,right_node,node
      integer, allocatable :: left_ids(:),right_ids(:)
      real(dp) :: left_low,left_high,right_low,right_high
      allocate(heap(2*size(y)));used=0;budget=self%max_leaf_nodes-1
      node=grow(active,0,0,0._dp,left_record,1)
      call heap_push(heap,used,left_record)
      do while(used>0)
        call heap_pop(heap,used,current);node=current%node
        if(current%is_leaf.or.budget<=0) then
          self%nodes_(node)%left=0;self%nodes_(node)%right=0
          self%nodes_(node)%feature=0;self%nodes_(node)%threshold=0
        else
          budget=budget-1
          left_ids=frontier_samples(current%first:current%pos-1);right_ids=frontier_samples(current%pos:current%last)
          call child_bounds(self%nodes_(node)%feature,current%lower_bound,current%upper_bound, &
            current%middle_value,left_low,left_high,right_low,right_high)
          left_node=grow(left_ids,current%depth+1,0, &
            current%left_impurity,left_record,current%first,left_low,left_high)
          right_node=grow(right_ids,current%depth+1,0, &
            current%right_impurity,right_record,current%pos,right_low,right_high)
          self%nodes_(node)%left=left_node;self%nodes_(node)%right=right_node
          call heap_push(heap,used,left_record);call heap_push(heap,used,right_record)
        end if
      end do
    end subroutine
    subroutine heap_push(heap,used,value)
        type(frontier_record), intent(inout) :: heap(:)
        integer, intent(inout) :: used
        type(frontier_record), intent(in) :: value
        integer :: hole,parent
        used=used+1;hole=used
        do while(hole>1)
          parent=hole/2
          if(.not.less(heap(parent)%improvement,value%improvement)) exit
          heap(hole)=heap(parent);hole=parent
        end do
        heap(hole)=value
      end subroutine
    subroutine heap_pop(heap,used,result)
        type(frontier_record), intent(inout) :: heap(:)
        integer, intent(inout) :: used
        type(frontier_record), intent(out) :: result
        type(frontier_record) :: value
        integer :: hole,child,parent
        result=heap(1);value=heap(used);used=used-1
        if(used==0) return
        hole=1;child=3
        do while(child<=used)
          if(less(heap(child)%improvement,heap(child-1)%improvement)) child=child-1
          heap(hole)=heap(child);hole=child;child=2*hole+1
        end do
        if(child-1==used) then
          heap(hole)=heap(used);hole=used
        end if
        do while(hole>1)
          parent=hole/2
          if(.not.less(heap(parent)%improvement,value%improvement)) exit
          heap(hole)=heap(parent);hole=parent
        end do
        heap(hole)=value
      end subroutine
    subroutine child_bounds(feature,lower,upper,middle,left_low,left_high,right_low,right_high)
      integer,intent(in)::feature
      real(dp),intent(in)::lower,upper,middle
      real(dp),intent(out)::left_low,left_high,right_low,right_high
      left_low=lower;right_low=lower;left_high=upper;right_high=upper
      if(monotonic(feature)==1)then
        left_high=middle;right_low=middle
      else if(monotonic(feature)==-1)then
        left_low=middle;right_high=middle
      end if
    end subroutine
    subroutine child_centers(sl,sr,wl,wr,value_left,value_right)
      real(dp),intent(in)::sl(:),sr(:),wl,wr
      real(dp),intent(out)::value_left,value_right
      if(criterion=='absolute_error')then
        value_left=median_left(1)%median();value_right=median_right(1)%median()
      else
        value_left=ieee_quotient(sl(1),wl);value_right=ieee_quotient(sr(1),wr)
      end if
    end subroutine
    logical function monotonic_split(feature,sl,sr,wl,wr,lower,upper)result(allowed)
      integer,intent(in)::feature
      real(dp),intent(in)::sl(:),sr(:),wl,wr,lower,upper
      real(dp)::value_left,value_right,difference
      allowed=.true.
      if(monotonic(feature)==0)return
      call child_centers(sl,sr,wl,wr,value_left,value_right)
      allowed=.false.
      if(ieee_is_nan(value_left).or.ieee_is_nan(value_right))return
      if(value_left<lower.or.value_right<lower.or.value_left>upper.or.value_right>upper)return
      difference=ieee_product(ieee_difference(value_left,value_right),real(monotonic(feature),dp))
      allowed=tree_less_equal(difference,0._dp)
    end function
    recursive integer function grow(ids,depth,known,inherited,record,range_start,lower_bound,upper_bound) result(node)
      integer, intent(in) :: ids(:),depth,known
      real(dp), intent(in) :: inherited
      type(frontier_record), optional, intent(out) :: record
      integer, optional, intent(in) :: range_start
      real(dp),optional,intent(in)::lower_bound,upper_bound
      real(dp) :: node_median(nout)
      integer, allocatable :: ordered(:),left(:),right(:),work(:)
      real(dp), allocatable :: feature_values(:)
      real(dp) :: sums(max(nout,size(classes))),sl(max(nout,size(classes))),sr(max(nout,size(classes)))
      real(dp) :: mass,squares,parent,wl,wr,sql,sqr,il,ir,proxy,best,low,high,threshold,best_threshold
      real(dp) :: best_left,best_right,best_wl,best_wr,improvement,difference,missing_mass,dummy_squares
      real(dp) :: missing_sums(max(nout,size(classes)))
      integer::n_missing,non_missing,search,best_missing,nleft
      logical::go_left,best_go_left,random_go_left
      integer :: n,fi,fj,drawn,found,visited,nconstant,f,cut,j,c,best_feature,left_node,right_node,first,last
      integer :: pos,best_pos,at,partition_end,sparse_negative,sparse_positive
      real(dp)::lower,upper,middle,value_left,value_right,left_low,left_high,right_low,right_high
      lower=ieee_value(0._dp,ieee_negative_inf);upper=ieee_value(0._dp,ieee_positive_inf)
      if(present(lower_bound))lower=lower_bound
      if(present(upper_bound))upper=upper_bound
      n=size(ids);call moments(ids,mass,sums,squares)
      node_median=0
      if(criterion=='absolute_error') then
        do c=1,nout
          call median_left(c)%clear();call median_right(c)%clear()
        end do
        do j=1,n
          do c=1,nout;call median_right(c)%push(target_value(ids(j),c),w(ids(j)));end do
        end do
        node_median=medians(median_right)
      end if
      if(work_splitter) then
        work=ids;allocate(feature_values(n))
        if(present(sparse_design))then
          do j=1,n;sparse_index(work(j))=j;end do
        end if
      end if
      if(self%node_count_==size(self%nodes_))then
        capacity=int(min(2_int64*size(self%nodes_),2_int64*size(y)-1))
        call require(capacity>self%node_count_,'tree node growth exceeds binary-tree capacity')
        call resize_tree_nodes(self,capacity)
      end if
      self%node_count_=self%node_count_+1; node=self%node_count_
      if(present(record)) then
        record%node=node;record%depth=depth;record%first=range_start;record%last=range_start+n-1
        record%lower_bound=lower;record%upper_bound=upper
      end if
      self%nodes_(node)%n_samples=n; self%nodes_(node)%weighted_n_samples=mass; self%nodes_(node)%depth=depth
      parent=inherited
      if(depth==0) then
        if(criterion=='absolute_error') then
          parent=absolute_impurity(ids,node_median,mass)
        else
          parent=impurity(mass,sums,squares,ids)
        end if
      end if
      self%nodes_(node)%impurity=parent
      if(size(classes)==0) then
        allocate(self%nodes_(node)%values(nout))
        if(criterion=='absolute_error') then
          self%nodes_(node)%values=node_median
        else
          do c=1,nout;self%nodes_(node)%values(c)=ieee_quotient(sums(c),mass);end do
        end if
        self%nodes_(node)%value=self%nodes_(node)%values(1)
      else
        c=size(classes)
        if(nout>1)c=class_offsets(2)-1
        allocate(self%nodes_(node)%probability(c))
        do c=1,size(self%nodes_(node)%probability)
          self%nodes_(node)%probability(c)=ieee_quotient(sums(c),mass)
        end do
        if(nout>1)then
          allocate(self%nodes_(node)%values(size(classes)))
          do c=1,size(classes);self%nodes_(node)%values(c)=ieee_quotient(sums(c),mass);end do
        end if
      end if
      if(constrained)then
        if(size(classes)==0)then
          if(less(self%nodes_(node)%value,lower))then
            self%nodes_(node)%value=lower
          else if(less(upper,self%nodes_(node)%value))then
            self%nodes_(node)%value=upper
          end if
          self%nodes_(node)%values(1)=self%nodes_(node)%value
        else
          if(less(self%nodes_(node)%probability(1),lower))then
            self%nodes_(node)%probability(1)=lower
          else if(less(upper,self%nodes_(node)%probability(1)))then
            self%nodes_(node)%probability(1)=upper
          end if
          if(size(classes)==2)self%nodes_(node)%probability(2)=ieee_difference(1._dp,self%nodes_(node)%probability(1))
        end if
      end if
      if(depth>=self%max_depth.or.n<min_split.or.n/2<min_leaf) return
      if(less(mass,ieee_product(2._dp,min_weight))) return
      if(.not.ieee_is_nan(parent)) then
        if(parent<=epsilon(1._dp)) return
      end if
      fi=size(x,2); found=0; drawn=0; visited=0; nconstant=known
      best=ieee_value(0._dp,ieee_negative_inf); best_feature=0; best_threshold=0
      best_left=0;best_right=0;best_wl=0;best_wr=0;best_pos=0;f=0;best_missing=0;best_go_left=.false.
      do while(fi>nconstant.and.(visited<nf.or.visited<=found+drawn))
        visited=visited+1; fj=drawn+modulo(next_random(),fi-found-drawn)
        if(fj<known) then
          call swap(all_features(drawn+1),all_features(fj+1)); drawn=drawn+1; cycle
        end if
        fj=fj+found; f=all_features(fj+1)
        if(work_splitter) then
          n_missing=0
          if(present(sparse_design))then
            call sparse_extract(work,feature_values,f,.not.self%random_thresholds,sparse_negative,sparse_positive)
            low=feature_values(1);high=low
            if(self%random_thresholds)then
              if(sparse_negative<sparse_positive)then
                low=0;high=0
              end if
              do j=1,sparse_negative-1
                low=min(low,feature_values(j));high=max(high,feature_values(j))
              end do
              do j=sparse_positive,n
                low=min(low,feature_values(j));high=max(high,feature_values(j))
              end do
            else
              high=feature_values(n)
            end if
          else if(missing_features(f))then
            call sort_missing_feature(work,feature_values,f,n_missing,.not.self%random_thresholds,low,high)
          else
            feature_values=training_value(work,f)
            if(self%random_thresholds)then
              low=feature_values(1);high=low
              do j=2,n
                if(less(feature_values(j),low))then
                  low=feature_values(j)
                else if(less(high,feature_values(j)))then
                  high=feature_values(j)
                end if
              end do
            else
              call sample_sort(feature_values,work)
            end if
          end if
          ordered=work;non_missing=n-n_missing
          if(non_missing==0)then
            call swap(all_features(fj+1),all_features(nconstant+1));found=found+1;nconstant=nconstant+1;cycle
          end if
          if(.not.self%random_thresholds)then
            low=feature_values(1);high=feature_values(non_missing)
          end if
        else
          ordered=ids(argsort(training_value(ids,f)));low=training_value(ordered(1),f);high=training_value(ordered(n),f)
        end if
        ! The tested sklearn 1.6.1 binary exports FEATURE_THRESHOLD=0.0,
        ! despite the 1e-7 initializer in its .pxd source. Keep distinct
        ! float32 values distinct, matching the observed binary behavior.
        if(tree_less_equal(high,low)) then
          call swap(all_features(fj+1),all_features(nconstant+1)); found=found+1; nconstant=nconstant+1; cycle
        end if
        fi=fi-1; call swap(all_features(fi+1),all_features(fj+1))
        first=min_leaf; last=n-min_leaf;random_go_left=.false.
        if(self%random_thresholds) then
          threshold=(high-low)*real(next_random(),dp)/2147483647._dp+low
          if(n_missing>0)random_go_left=modulo(next_random(),2)==1
          if(.not.ieee_is_nan(threshold))then
            if(threshold==high)threshold=low
          end if
          if(work_splitter) then
            if(present(sparse_design))then
              cut=sparse_partition(work,feature_values,threshold,sparse_negative,sparse_positive)
            else
            at=1;partition_end=non_missing+1
            do while(at<partition_end)
              if(tree_less_equal(feature_values(at),threshold)) then
                at=at+1
              else
                partition_end=partition_end-1;call sort_swap(feature_values,work,at,partition_end)
              end if
            end do
            cut=partition_end-1
            end if
            ordered=work
          else
            cut=count(training_value(ordered,f)<=threshold)
          end if
          first=cut;last=cut
        end if
        missing_mass=0;missing_sums=0
        if(n_missing>0)call moments(ordered(n-n_missing+1:),missing_mass,missing_sums,dummy_squares)
        do search=0,merge(2,0,n_missing>0.and..not.self%random_thresholds)
        go_left=search==1
        if(self%random_thresholds)go_left=random_go_left
        if(n_missing>0.and..not.self%random_thresholds)then
          first=1;last=non_missing-1
          if(search==2)then
            first=non_missing;last=non_missing
          end if
        end if
        pos=0;wl=0;sl=0
        if(go_left)then
          wl=missing_mass;sl=missing_sums
        end if
        if(criterion=='absolute_error') call reset_medians()
        do cut=first,last
          nleft=cut;if(go_left)nleft=cut+n_missing
          if(nleft<min_leaf.or.n-nleft<min_leaf) cycle
          if(search==2)then
            threshold=ieee_value(0._dp,ieee_positive_inf)
          else if(.not.self%random_thresholds) then
            if(tree_less_equal(training_value(ordered(cut+1),f),training_value(ordered(cut),f))) cycle
            threshold=training_value(ordered(cut),f)/2+training_value(ordered(cut+1),f)/2
            if(.not.ieee_is_nan(threshold))then
              if(threshold==training_value(ordered(cut+1),f))threshold=training_value(ordered(cut),f)
            end if
          end if
          if(n_missing>0)then
            call missing_update(ordered,cut,pos,mass,sums,n_missing,missing_mass,missing_sums,go_left,wl,sl,wr,sr)
            sql=0;sqr=0
            if(source_regression)then
              sql=missing_squares(ordered,cut,n_missing,go_left);sqr=ieee_difference(squares,sql)
            end if
          else if(size(classes)>0) then
            call classification_update(ordered,cut,pos,mass,sums,wl,sl,wr,sr);sql=0;sqr=0
          else if(criterion=='absolute_error') then
            call median_update(ordered,cut,pos,mass,wl,wr,median_left,median_right);sql=0;sqr=0
          else if(source_regression) then
            call classification_update(ordered,cut,pos,mass,sums,wl,sl,wr,sr)
            sql=regression_squares(ordered(:cut));sqr=ieee_difference(squares,sql)
          else
            call moments(ordered(:cut),wl,sl,sql);wr=ieee_difference(mass,wl)
            do c=1,size(sums)
              sr(c)=ieee_difference(sums(c),sl(c))
            end do
            sqr=ieee_difference(squares,sql)
          end if
          if(less(wl,min_weight).or.less(wr,min_weight)) cycle
          ! The source missing-only candidate bypasses its monotonic check.
          if(search/=2)then
            if(.not.monotonic_split(f,sl,sr,wl,wr,lower,upper))cycle
          end if
          if(criterion=='absolute_error') then
            il=absolute_impurity(ordered(:cut),medians(median_left),wl)
            ir=absolute_impurity(ordered(cut+1:),medians(median_right),wr)
          else
            il=impurity(wl,sl,sql,ordered(:cut));ir=impurity(wr,sr,sqr,ordered(cut+1:))
          end if
          if(size(classes)==0) then
            if(nout>1.and.criterion/='absolute_error')then
              proxy=joint_proxy(sl,sr,wl,wr)
            else
            select case(criterion)
            case('absolute_error')
              proxy=ieee_difference(-ieee_product(wr,ir),ieee_product(wl,il))
            case('friedman_mse')
              difference=ieee_difference(ieee_product(wr,sl(1)),ieee_product(wl,sr(1)))
              proxy=ieee_quotient(ieee_product(difference,difference),ieee_product(wl,wr))
            case('poisson')
              ! sklearn.tree._utils.log uses base two for the split proxy.
              ! The deviance itself uses the natural logarithm (scipy xlogy).
              if(.not.ieee_is_nan(sl(1))) then
                if(sl(1)<=10*epsilon(1._dp)) cycle
              end if
              if(.not.ieee_is_nan(sr(1))) then
                if(sr(1)<=10*epsilon(1._dp)) cycle
              end if
              proxy=ieee_difference(ieee_product(sl(1),ieee_quotient(tree_log(ieee_quotient(sl(1),wl)),log(2._dp))), &
                -ieee_product(sr(1),ieee_quotient(tree_log(ieee_quotient(sr(1),wr)),log(2._dp))))
            case default
              proxy=ieee_difference(ieee_quotient(ieee_product(sl(1),sl(1)),wl), &
                -ieee_quotient(ieee_product(sr(1),sr(1)),wr))
            end select
            end if
          else
            proxy=ieee_difference(-ieee_product(wr,ir),ieee_product(wl,il))
          end if
          if(ieee_is_nan(proxy)) cycle
          if(proxy>best) then
            best=proxy;best_feature=f;best_threshold=threshold;best_pos=cut;best_missing=n_missing
            best_go_left=go_left
            if(n_missing==0)best_go_left=cut>n-cut
            best_left=il; best_right=ir; best_wl=wl; best_wr=wr
          end if
        end do
        end do
      end do
      all_features(:known)=constants(:known); constants(known+1:nconstant)=all_features(known+1:nconstant)
      if(best_feature==0) return
      if(work_splitter) then
        if(.not.self%random_thresholds.or.f/=best_feature)then
          if(best_missing>0)then
            call partition_missing_final(work,best_feature,best_threshold,best_missing)
          else
            call partition_final(work,best_feature,best_threshold)
          end if
        end if
        pos=0;wl=0;sl=0
        if(best_missing>0)then
          call moments(work(n-best_missing+1:),missing_mass,missing_sums,dummy_squares)
          if(best_go_left)then
            wl=missing_mass;sl=missing_sums
          end if
          call missing_update(work,best_pos,pos,mass,sums,best_missing,missing_mass,missing_sums,best_go_left,wl,sl,wr,sr)
          sql=0;sqr=0
          if(source_regression)then
            sql=missing_squares(work,best_pos,best_missing,best_go_left);sqr=ieee_difference(squares,sql)
          end if
          best_left=impurity(wl,sl,sql,work(:best_pos));best_right=impurity(wr,sr,sqr,work(best_pos+1:))
        else if(criterion=='absolute_error') then
          call reset_medians()
          call median_update(work,best_pos,pos,mass,wl,wr,median_left,median_right)
          best_left=absolute_impurity(work(:best_pos),medians(median_left),wl)
          best_right=absolute_impurity(work(best_pos+1:),medians(median_right),wr)
        else
          call classification_update(work,best_pos,pos,mass,sums,wl,sl,wr,sr)
          sql=0;sqr=0
          if(source_regression) then
            sql=regression_squares(work(:best_pos));sqr=ieee_difference(squares,sql)
          end if
          best_left=impurity(wl,sl,sql,work(:best_pos))
          best_right=impurity(wr,sr,sqr,work(best_pos+1:))
        end if
        best_wl=wl;best_wr=wr
      end if
      improvement=ieee_difference(parent,ieee_product(ieee_quotient(best_wr,mass),best_right))
      improvement=ieee_difference(improvement,ieee_product(ieee_quotient(best_wl,mass),best_left))
      improvement=ieee_product(ieee_quotient(mass,root_weight),improvement)
      if(criterion=='friedman_mse') then
        if(nout>1)then
          difference=ieee_quotient(ieee_difference(ieee_product(wr,ieee_total(sl)), &
            ieee_product(wl,ieee_total(sr))),real(nout,dp))
        else
          difference=ieee_difference(ieee_product(wr,sl(1)),ieee_product(wl,sr(1)))
        end if
        improvement=ieee_quotient(ieee_product(difference,difference),ieee_product(ieee_product(wl,wr),mass))
      end if
      if(.not.ieee_is_nan(improvement)) then
        if(ieee_difference(improvement,-epsilon(1._dp))<self%min_impurity_decrease) return
      end if
      self%nodes_(node)%feature=best_feature;self%nodes_(node)%threshold=best_threshold
      self%nodes_(node)%missing_go_left=best_go_left
      middle=0
      if(monotonic(best_feature)/=0)then
        if(criterion=='absolute_error')then
          call child_centers(sl,sr,wl,wr,value_left,value_right)
          middle=ieee_quotient(ieee_difference(value_left,-value_right),2._dp)
        else
          middle=ieee_difference(ieee_quotient(sl(1),ieee_product(2._dp,wl)), &
            -ieee_quotient(sr(1),ieee_product(2._dp,wr)))
        end if
      end if
      if(best_missing>0.and.best_go_left)then
        do j=1,best_missing
          call swap(work(best_pos+j),work(n-j+1))
        end do
        best_pos=best_pos+best_missing
      end if
      if(present(record)) then
        frontier_samples(range_start:range_start+n-1)=work
        record%is_leaf=.false.;record%pos=range_start+best_pos
        record%improvement=improvement;record%left_impurity=best_left;record%right_impurity=best_right
        record%middle_value=middle;record%known=nconstant
        return
      end if
      if(work_splitter) then
        left=work(:best_pos);right=work(best_pos+1:)
      else
        left=pack(ids,training_value(ids,best_feature)<=best_threshold);right=pack(ids,training_value(ids,best_feature)>best_threshold)
      end if
      call child_bounds(best_feature,lower,upper,middle,left_low,left_high,right_low,right_high)
      left_node=grow(left,depth+1,nconstant,best_left,lower_bound=left_low,upper_bound=left_high)
      right_node=grow(right,depth+1,nconstant,best_right,lower_bound=right_low,upper_bound=right_high)
      self%nodes_(node)%left=left_node; self%nodes_(node)%right=right_node
    end function
  end subroutine

  function classification_weights(self,y,sample_weight)result(weights)
    class(decision_tree_classifier),intent(in)::self
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::weights(:),factors(:)
    integer::i
    call require(self%class_weight=='none'.or.self%class_weight=='balanced','tree class weight mode must be none or balanced')
    call require(.not.(allocated(self%class_weight_values).and.allocated(self%class_weight_values_multi)), &
      'tree scalar and per-output class weight maps conflict')
    call require(self%class_weight=='none'.or..not.(allocated(self%class_weight_values).or. &
      allocated(self%class_weight_values_multi)),'tree class weight map conflicts with balanced mode')
    allocate(weights(size(y,1)));weights=1
    if(present(sample_weight))then
      call require(size(sample_weight)==size(y,1),'tree sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'tree sample weights must be finite')
      weights=sample_weight
    end if
    if(allocated(self%class_weight_values))then
      call require(size(y,2)==1,'joint tree class weights require per-output maps')
      factors=compute_sample_weight(y(:,1),class_weight=self%class_weight_values)
    else if(allocated(self%class_weight_values_multi))then
      if(size(y,2)==1)then
        call require(size(self%class_weight_values_multi)==0,'single-output tree class weights require a scalar map')
        factors=spread(1._dp,1,size(y,1))
      else
        factors=compute_sample_weight(y,class_weight=self%class_weight_values_multi)
      end if
    else if(self%class_weight=='balanced')then
      factors=compute_sample_weight(y,mode='balanced')
    end if
    if(allocated(factors))then
      do i=1,size(weights);weights(i)=ieee_product(weights(i),factors(i));end do
    end if
  end function
  subroutine classifier_fit(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_classifier), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    integer,allocatable::flat(:)
    call check_tree_training(self,x,size(y),self%criterion)
    call require(any(self%criterion==['gini    ','entropy ','log_loss']),'unknown tree criterion')
    call prepare_class_labels(self,reshape(y,[size(y),1]),flat)
    block
      real(dp),allocatable::weights(:)
      weights=classification_weights(self,reshape(y,[size(y),1]),sample_weight)
      call build_weighted_tree(self,x,real(y,dp),self%classes_,self%criterion,weights,expanded_class_weight=.true.,random_stream=random_state)
    end block
  end subroutine
  ! Forests supply an outer-validated missing mask even with monotonic controls.
  subroutine fit_forest_classifier(self,x,y,w)
    class(decision_tree_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:),w(:)
    integer,intent(in)::y(:,:)
    integer,allocatable::flat(:)
    call require(any(self%criterion==['gini    ','entropy ','log_loss']),'unknown tree criterion')
    call prepare_class_labels(self,y,flat)
    call build_weighted_tree(self,x,real(y(:,1),dp),flat,self%criterion,w, &
      class_targets=y,class_offsets=self%class_offsets_,forest_input=.true.)
  end subroutine
  subroutine fit_forest_regressor(self,x,y,w)
    class(decision_tree_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:),w(:)
    call require(size(y,2)>0,'forest tree targets require at least one output')
    call build_weighted_tree(self,x,y(:,1),[integer::],self%criterion,w,targets=y,forest_input=.true.)
  end subroutine
  ! Internal IsolationForest adapter for sklearn's ExtraTree.fit(check_input=False).
  ! Its bagging path supplies no missing-feature mask, unlike public tree fitting.
  subroutine fit_isolation_tree_dense(self,x,y,sample_weight)
    use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
    type(decision_tree_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call build_weighted_tree(self,x,y,[integer::],self%criterion,sample_weight,check_input=.false.)
    if(self%nodes_(1)%n_samples==0)then
      ! Preserve the established finite adapter for an empty weighted root.
      self%nodes_(1)%value=0;self%nodes_(1)%values=0;self%nodes_(1)%impurity=0
      self%feature_importances_=0
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine fit_isolation_tree_csc(self,x,y,sample_weight)
    use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
    type(decision_tree_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight(:)
    real(dp),allocatable::dummy(:,:)
    type(ieee_status_type)::status
    allocate(dummy(0,x%n_cols))
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call build_weighted_tree(self,dummy,y,[integer::],self%criterion,sample_weight,check_input=.false.,sparse_design=x)
    if(self%nodes_(1)%n_samples==0)then
      ! Preserve the established finite adapter for an empty weighted root.
      self%nodes_(1)%value=0;self%nodes_(1)%values=0;self%nodes_(1)%impurity=0
      self%feature_importances_=0
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine regressor_fit(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    if(present(random_state))call check_x(reshape(y,[size(y),1]))
    if(present(sample_weight)) then
      call build_weighted_tree(self,x,y,[integer::],self%criterion,sample_weight,random_stream=random_state)
    else
      call build_weighted_tree(self,x,y,[integer::],self%criterion,spread(1._dp,1,size(y)),random_stream=random_state)
    end if
  end subroutine
  ! Internal ensemble entry: consume the same mutable RandomState as sklearn.
  subroutine regressor_fit_with_rng(self,x,y,random_stream,sample_weight)
    class(decision_tree_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    type(legacy_random_state),intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    select type(self)
    class is(extra_tree_regressor)
      self%random_thresholds=.true.
    end select
    if(present(sample_weight))then
      call build_weighted_tree(self,x,y,[integer::],self%criterion,sample_weight,random_stream=random_stream)
    else
      call build_weighted_tree(self,x,y,[integer::],self%criterion,spread(1._dp,1,size(y)),random_stream=random_stream)
    end if
  end subroutine
  subroutine regressor_fit_multi_with_rng(self,x,y,random_stream,sample_weight)
    class(decision_tree_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    type(legacy_random_state),intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    call check_tree_training(self,x,size(y,1),self%criterion);call require(size(y,2)>0,'tree targets require at least one output')
    select type(self)
    class is(extra_tree_regressor);self%random_thresholds=.true.
    end select
    if(present(sample_weight))then
      call build_weighted_tree(self,x,y(:,1),[integer::],self%criterion,sample_weight,targets=y,random_stream=random_stream)
    else
      call build_weighted_tree(self,x,y(:,1),[integer::],self%criterion,spread(1._dp,1,size(y,1)),targets=y,random_stream=random_stream)
    end if
  end subroutine
  subroutine regressor_fit_csc_multi_with_rng(self,x,y,random_stream,sample_weight)
    class(decision_tree_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    type(legacy_random_state),intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    type(csc_matrix)::design
    real(dp),allocatable::dummy(:,:),weights(:)
    call require(size(y,2)>0,'regression targets require at least one output')
    design=prepare_tree_training_csc(x,size(y,1));allocate(dummy(0,x%n_cols))
    weights=spread(1._dp,1,size(y,1));if(present(sample_weight))weights=sample_weight
    select type(self)
    class is(extra_tree_regressor);self%random_thresholds=.true.
    end select
    call build_weighted_tree(self,dummy,y(:,1),[integer::],self%criterion,weights, &
      targets=y,check_input=.false.,sparse_design=design,random_stream=random_stream)
  end subroutine
  subroutine regressor_fit_csc_single_with_rng(self,x,y,random_stream,sample_weight)
    class(decision_tree_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    type(legacy_random_state),intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    call regressor_fit_csc_multi_with_rng(self,x,reshape(y,[size(y),1]),random_stream,sample_weight)
  end subroutine
  subroutine regressor_fit_csr_single_with_rng(self,x,y,random_stream,sample_weight)
    class(decision_tree_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    type(legacy_random_state),intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    call regressor_fit_csc_single_with_rng(self,csc_from_csr(x),y,random_stream,sample_weight)
  end subroutine
  subroutine regressor_fit_csr_multi_with_rng(self,x,y,random_stream,sample_weight)
    class(decision_tree_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    type(legacy_random_state),intent(inout)::random_stream
    real(dp),optional,intent(in)::sample_weight(:)
    call regressor_fit_csc_multi_with_rng(self,csc_from_csr(x),y,random_stream,sample_weight)
  end subroutine
  ! Internal boosting entry: already validated/canonical float32 CSC, with
  ! the controller's mutable RandomState (ensemble/_gb.py, BSD-3-Clause).
  subroutine fit_boosting_tree(self,x,y,random_stream,sample_weight)
    class(decision_tree_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight(:)
    type(legacy_random_state),intent(inout)::random_stream
    real(dp),allocatable::dummy(:,:)
    allocate(dummy(0,x%n_cols))
    call build_weighted_tree(self,dummy,y,[integer::],self%criterion,sample_weight, &
      random_stream=random_stream,check_input=.false.,sparse_design=x)
  end subroutine
  subroutine prepare_class_labels(self,y,flat)
    class(decision_tree_classifier),intent(inout)::self
    integer,intent(in)::y(:,:)
    integer,allocatable,intent(out)::flat(:)
    integer::k,q
    q=size(y,2);call require(q>0,'classification targets require at least one output')
    if(allocated(self%classes_multi_))deallocate(self%classes_multi_,self%n_classes_,self%class_offsets_)
    allocate(self%classes_multi_(q),self%n_classes_(q),self%class_offsets_(q+1))
    self%class_offsets_(1)=1
    do k=1,q
      self%classes_multi_(k)%values=unique_labels(y(:,k));self%n_classes_(k)=size(self%classes_multi_(k)%values)
      call require(self%class_offsets_(k)<=huge(1)-self%n_classes_(k),'joint class count exceeds integer capacity')
      self%class_offsets_(k+1)=self%class_offsets_(k)+self%n_classes_(k)
    end do
    self%classes_=self%classes_multi_(1)%values
    allocate(flat(self%class_offsets_(q+1)-1))
    do k=1,q;flat(self%class_offsets_(k):self%class_offsets_(k+1)-1)=self%classes_multi_(k)%values;end do
  end subroutine
  subroutine classifier_fit_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    integer,allocatable::flat(:)
    real(dp),allocatable::weights(:)
    call check_tree_training(self,x,size(y,1),self%criterion)
    call require(any(self%criterion==['gini    ','entropy ','log_loss']),'unknown tree criterion')
    call prepare_class_labels(self,y,flat)
    weights=classification_weights(self,y,sample_weight)
    call build_weighted_tree(self,x,real(y(:,1),dp),flat,self%criterion,weights, &
      class_targets=y,class_offsets=self%class_offsets_,expanded_class_weight=.true.,random_stream=random_state)
  end subroutine
  subroutine regressor_fit_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call check_tree_training(self,x,size(y,1),self%criterion);call require(size(y,2)>0,'tree targets require at least one output')
    if(present(sample_weight))then
      call build_weighted_tree(self,x,y(:,1),[integer::],self%criterion,sample_weight,targets=y,random_stream=random_state)
    else
      call build_weighted_tree(self,x,y(:,1),[integer::],self%criterion,spread(1._dp,1,size(y,1)),targets=y,random_stream=random_state)
    end if
  end subroutine
  subroutine extra_classifier_fit(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(extra_tree_classifier), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp) :: weights(size(y))
    integer :: nf
    integer,allocatable::flat(:)
    call check_tree_training(self,x,size(y),self%criterion); self%random_thresholds=.true.
    call require(any(self%criterion==['gini    ','entropy ','log_loss']),'unknown tree criterion')
    call prepare_class_labels(self,reshape(y,[size(y),1]),flat)
    weights=classification_weights(self,reshape(y,[size(y),1]),sample_weight)
    nf=self%feature_control_%resolve(self%max_features,size(x,2),.true.)
    call build_weighted_tree(self,x,real(y,dp),self%classes_,self%criterion,weights,nf,expanded_class_weight=.true.,random_stream=random_state)
  end subroutine
  subroutine extra_regressor_fit(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(extra_tree_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp) :: weights(size(y))
    if(present(random_state))call check_x(reshape(y,[size(y),1]))
    call check_tree_training(self,x,size(y),self%criterion); self%random_thresholds=.true.; weights=1
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y),'tree sample weight length mismatch'); weights=sample_weight
    end if
    call build_weighted_tree(self,x,y,[integer::],self%criterion,weights,random_stream=random_state)
  end subroutine
  subroutine extra_classifier_fit_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(extra_tree_classifier),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    integer,allocatable::flat(:)
    integer::nf
    real(dp),allocatable::weights(:)
    call check_tree_training(self,x,size(y,1),self%criterion);self%random_thresholds=.true.
    call require(any(self%criterion==['gini    ','entropy ','log_loss']),'unknown tree criterion')
    call prepare_class_labels(self,y,flat)
    nf=self%feature_control_%resolve(self%max_features,size(x,2),.true.)
    weights=classification_weights(self,y,sample_weight)
    call build_weighted_tree(self,x,real(y(:,1),dp),flat,self%criterion,weights,nf, &
      class_targets=y,class_offsets=self%class_offsets_,expanded_class_weight=.true.,random_stream=random_state)
  end subroutine
  subroutine extra_regressor_fit_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(extra_tree_regressor),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call check_tree_training(self,x,size(y,1),self%criterion);call require(size(y,2)>0,'tree targets require at least one output')
    self%random_thresholds=.true.
    if(present(sample_weight))then
      call build_weighted_tree(self,x,y(:,1),[integer::],self%criterion,sample_weight,targets=y,random_stream=random_state)
    else
      call build_weighted_tree(self,x,y(:,1),[integer::],self%criterion,spread(1._dp,1,size(y,1)),targets=y,random_stream=random_state)
    end if
  end subroutine
  subroutine pruning_mask(self,leaves,path,alpha)
    class(tree_storage), intent(in) :: self
    logical, allocatable, intent(out) :: leaves(:)
    type(tree_pruning_path), intent(out) :: path
    real(dp), optional, intent(in) :: alpha
    integer :: left(self%node_count_),right(self%node_count_),i
    real(dp) :: mass(self%node_count_),impurity(self%node_count_)
    do i=1,self%node_count_
      left(i)=self%nodes_(i)%left;right(i)=self%nodes_(i)%right
      mass(i)=self%nodes_(i)%weighted_n_samples;impurity(i)=self%nodes_(i)%impurity
    end do
    call weakest_link_pruning(left,right,mass,impurity,leaves,path,alpha)
  end subroutine
  function fitted_pruning_path(self) result(path)
    class(tree_storage), intent(in) :: self
    type(tree_pruning_path) :: path
    logical, allocatable :: leaves(:)
    call pruning_mask(self,leaves,path)
  end function
  subroutine prune_fitted_tree(self)
    class(tree_storage), intent(inout) :: self
    type(tree_pruning_path) :: path
    type(tree_node), allocatable :: original(:)
    logical, allocatable :: leaves(:),is_left(:)
    integer,allocatable::old_stack(:),parent_stack(:),depth_stack(:)
    integer::used,old,parent,depth,node
    logical::left_child
    call pruning_mask(self,leaves,path,self%ccp_alpha)
    call move_alloc(self%nodes_,original)
    allocate(self%nodes_(2*count(leaves)-1));self%node_count_=0
    allocate(old_stack(size(original)),parent_stack(size(original)),depth_stack(size(original)),is_left(size(original)))
    used=1;old_stack(1)=1;parent_stack(1)=0;depth_stack(1)=0;is_left(1)=.false.
    do while(used>0)
      old=old_stack(used);parent=parent_stack(used);depth=depth_stack(used);left_child=is_left(used);used=used-1
      self%node_count_=self%node_count_+1;node=self%node_count_
      self%nodes_(node)=original(old);self%nodes_(node)%depth=depth
      if(parent>0)then
        if(left_child)then
          self%nodes_(parent)%left=node
        else
          self%nodes_(parent)%right=node
        end if
      end if
      if(leaves(old)) then
        self%nodes_(node)%left=0;self%nodes_(node)%right=0
        self%nodes_(node)%feature=0;self%nodes_(node)%threshold=0
        ! Source _add_node leaves retain zero-initialized missing-direction metadata.
        self%nodes_(node)%missing_go_left=.false.
      else
        used=used+1;old_stack(used)=original(old)%right;parent_stack(used)=node;depth_stack(used)=depth+1;is_left(used)=.false.
        used=used+1;old_stack(used)=original(old)%left;parent_stack(used)=node;depth_stack(used)=depth+1;is_left(used)=.true.
      end if
    end do
  end subroutine
  function classifier_pruning_path(self,x,y,sample_weight,random_state) result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(tree_pruning_path) :: path
    class(decision_tree_classifier), allocatable :: copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function
  function regressor_pruning_path(self,x,y,sample_weight,random_state) result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(tree_pruning_path) :: path
    class(decision_tree_regressor), allocatable :: copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function
  function classifier_pruning_multi(self,x,y,sample_weight,random_state)result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(tree_pruning_path)::path
    class(decision_tree_classifier),allocatable::copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function
  function regressor_pruning_multi(self,x,y,sample_weight,random_state)result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(tree_pruning_path)::path
    class(decision_tree_regressor),allocatable::copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function
  subroutine check_tree_queries_dense(self,x)
    class(tree_storage), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: i,j
    call require(allocated(self%nodes_),'decision tree is not fitted')
    if(self%weighted_fit_) then
      call require(size(x,1)>0.and.size(x,2)==self%n_features_in_,'tree query feature shape mismatch')
      if(allocated(self%monotonic_cst)) &
        call require(all(ieee_is_finite(x)),'monotonic trees reject missing queries')
      select type(self)
      class is(decision_tree_regressor)
        if(self%criterion=='absolute_error') call require(all(ieee_is_finite(x)),'absolute-error trees reject missing queries')
      end select
      call require(all(ieee_is_finite(x).or.ieee_is_nan(x)),'tree queries contain infinity')
      do j=1,size(x,2)
        do i=1,size(x,1)
          if(ieee_is_nan(x(i,j))) cycle
          call require(abs(x(i,j))<=real(huge(0._real32),dp),'tree query features exceed float32 range')
        end do
      end do
    else
      call check_xy(transpose(x),self%n_features_in_)
    end if
  end subroutine
  subroutine check_tree_prediction(self,x,check_input)
    class(tree_storage),intent(in)::self
    real(dp),intent(in)::x(:,:)
    logical,optional,intent(in)::check_input
    logical::validate
    validate=.true.;if(present(check_input))validate=check_input
    if(validate)then
      call check_tree_queries(self,x)
    else
      call require(allocated(self%nodes_),'decision tree is not fitted')
      call require(size(x,2)==self%n_features_in_,'tree query feature shape mismatch')
    end if
  end subroutine
  function tree_apply(self,x,check_input) result(leaves)
    class(tree_storage), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    logical,optional,intent(in)::check_input
    integer :: leaves(size(x,1)),i,node,f,j
    real(dp) :: value
    call check_tree_prediction(self,x,check_input)
    do i=1,size(x,1)
      node=1
      do while(self%nodes_(node)%left>0)
        f=self%nodes_(node)%feature
        if(self%weighted_fit_) then
          if(ieee_is_nan(x(i,f))) then
            if(self%nodes_(node)%missing_go_left) then
              node=self%nodes_(node)%left
            else
              node=self%nodes_(node)%right
            end if
            cycle
          end if
          value=real(real(x(i,f),real32),dp)
        else
          value=x(i,f)
        end if
        if(tree_less_equal(value,self%nodes_(node)%threshold)) then
          node=self%nodes_(node)%left
        else
          node=self%nodes_(node)%right
        end if
      end do
      leaves(i)=node
    end do
  end function
  integer function indicator_child(self,node,row) result(child)
    class(tree_storage), intent(in) :: self
    integer, intent(in) :: node
    real(dp), intent(in) :: row(:)
    integer :: f
    real(dp) :: value
    f=self%nodes_(node)%feature
    ! sklearn 1.6.1 _decision_path_dense sends NaNs right, unlike apply.
    child=self%nodes_(node)%right
    if(ieee_is_nan(row(f))) return
    value=row(f)
    if(self%weighted_fit_) value=real(real(value,real32),dp)
    if(tree_less_equal(value,self%nodes_(node)%threshold)) child=self%nodes_(node)%left
  end function
  function tree_decision_path(self,x,check_input) result(indicator)
    class(tree_storage), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    logical,optional,intent(in)::check_input
    type(csr_matrix) :: indicator
    integer :: i,node,k
    integer(int64) :: stored
    call check_tree_prediction(self,x,check_input)
    call require(size(x,1)<huge(1),'tree decision-path row count exceeds integer range')
    indicator%n_rows=size(x,1);indicator%n_cols=self%node_count_
    allocate(indicator%indptr(size(x,1)+1));indicator%indptr(1)=1;stored=1
    do i=1,size(x,1)
      node=1
      do
        stored=stored+1
        call require(stored<=int(huge(1),int64),'tree decision-path stored count exceeds integer range')
        if(self%nodes_(node)%left==0) exit
        node=indicator_child(self,node,x(i,:))
      end do
      indicator%indptr(i+1)=int(stored)
    end do
    allocate(indicator%indices(int(stored)-1),indicator%data(int(stored)-1));indicator%data=1
    do i=1,size(x,1)
      node=1;k=indicator%indptr(i)
      do
        indicator%indices(k)=node;k=k+1
        if(self%nodes_(node)%left==0) exit
        node=indicator_child(self,node,x(i,:))
      end do
    end do
    call indicator%validate()
  end function
  integer function tree_depth(self) result(depth)
    class(tree_storage), intent(in) :: self
    call require(allocated(self%nodes_),'decision tree is not fitted')
    depth=maxval(self%nodes_(:self%node_count_)%depth)
  end function
  integer function tree_leaves(self) result(n)
    class(tree_storage), intent(in) :: self
    call require(allocated(self%nodes_),'decision tree is not fitted')
    n=count(self%nodes_(:self%node_count_)%left==0)
  end function
  function classifier_proba(self,x,check_input) result(prob)
    class(decision_tree_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    logical,optional,intent(in)::check_input
    real(dp), allocatable :: prob(:,:)
    integer :: leaves(size(x,1)),i
    call require(self%n_outputs_==1,'joint classification probabilities require predict_proba_multi')
    leaves=self%apply(x,check_input); allocate(prob(size(x,1),size(self%classes_)))
    do i=1,size(x,1)
      prob(i,:)=self%nodes_(leaves(i))%probability
    end do
  end function
  function classifier_predict(self,x,check_input) result(y)
    class(decision_tree_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    logical,optional,intent(in)::check_input
    integer :: y(size(x,1)),i
    real(dp), allocatable :: prob(:,:)
    call require(self%n_outputs_==1,'joint classification prediction requires predict_multi')
    prob=self%predict_proba(x,check_input)
    do i=1,size(y)
      if(self%weighted_fit_) then
        y(i)=self%classes_(ieee_argmax(prob(i,:)))
      else
        y(i)=self%classes_(maxloc(prob(i,:),dim=1))
      end if
    end do
  end function
  real(dp) function classifier_score(self,x,y,sample_weight) result(v)
    class(decision_tree_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    integer, allocatable :: predicted(:)
    real(dp) :: mass
    predicted=self%predict(x)
    call require(size(y)==size(predicted),'tree score target length mismatch')
    call check_score_weights(sample_weight,size(y))
    if(present(sample_weight)) then
      mass=ieee_total(sample_weight)
      if(.not.ieee_is_nan(mass)) call require(mass/=0,'tree score weights must have a nonzero sum')
      v=ieee_mean(merge(1._dp,0._dp,y==predicted),sample_weight)
    else
      v=accuracy_score(y,predicted)
    end if
  end function
  function regressor_predict(self,x,check_input) result(y)
    class(decision_tree_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    logical,optional,intent(in)::check_input
    real(dp) :: y(size(x,1))
    integer :: leaves(size(x,1)),i
    call require(self%n_outputs_==1,'joint tree prediction requires predict_multi')
    leaves=self%apply(x,check_input)
    do i=1,size(y)
      y(i)=self%nodes_(leaves(i))%value
    end do
  end function
  function classifier_proba_multi(self,x,check_input)result(prob)
    class(decision_tree_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    logical,optional,intent(in)::check_input
    type(tree_probability),allocatable::prob(:)
    integer::leaves(size(x,1)),i,k,first,last
    leaves=self%apply(x,check_input);allocate(prob(self%n_outputs_))
    do k=1,self%n_outputs_
      allocate(prob(k)%values(size(x,1),self%n_classes_(k)))
      first=self%class_offsets_(k);last=self%class_offsets_(k+1)-1
      do i=1,size(x,1)
        if(self%n_outputs_==1)then
          prob(k)%values(i,:)=self%nodes_(leaves(i))%probability
        else
          prob(k)%values(i,:)=self%nodes_(leaves(i))%values(first:last)
        end if
      end do
    end do
  end function
  function classifier_predict_multi(self,x,check_input)result(y)
    class(decision_tree_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    logical,optional,intent(in)::check_input
    integer,allocatable::y(:,:)
    type(tree_probability),allocatable::prob(:)
    integer::i,k
    prob=self%predict_proba_multi(x,check_input);allocate(y(size(x,1),self%n_outputs_))
    do k=1,self%n_outputs_
      do i=1,size(x,1)
        y(i,k)=self%classes_multi_(k)%values(ieee_argmax(prob(k)%values(i,:)))
      end do
    end do
  end function
  real(dp)function classifier_score_multi(self,x,y,sample_weight)result(value)
    class(decision_tree_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=accuracy_score(y,self%predict_multi(x),sample_weight=sample_weight)
  end function
  function regressor_predict_multi(self,x,check_input)result(y)
    class(decision_tree_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    logical,optional,intent(in)::check_input
    real(dp),allocatable::y(:,:)
    integer::leaves(size(x,1)),i
    leaves=self%apply(x,check_input);allocate(y(size(x,1),self%n_outputs_))
    do i=1,size(x,1)
      if(self%n_outputs_==1)then
        y(i,1)=self%nodes_(leaves(i))%value
      else
        y(i,:)=self%nodes_(leaves(i))%values
      end if
    end do
  end function
  real(dp)function regressor_score_multi(self,x,y,sample_weight)result(value)
    class(decision_tree_regressor),intent(in)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict_multi(x),sample_weight=sample_weight)
  end function
  real(dp) function regressor_score(self,x,y,sample_weight) result(v)
    class(decision_tree_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable :: predicted(:),numerators(:),denominators(:)
    real(dp) :: center,num,den,mass
    integer :: i
    predicted=self%predict(x)
    call require(size(y)==size(predicted),'tree score target length mismatch')
    call require(all(ieee_is_finite(y)),'tree regression score targets must be finite')
    call require(all(ieee_is_finite(predicted)),'tree regression score predictions must be finite')
    call check_score_weights(sample_weight,size(y))
    if(size(y)<2) then
      v=ieee_value(0._dp,ieee_quiet_nan); return
    end if
    if(present(sample_weight)) then
      mass=ieee_total(sample_weight)
      if(.not.ieee_is_nan(mass)) call require(mass/=0,'tree score weights must have a nonzero sum')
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
  subroutine check_score_weights(weights,n)
    real(dp), intent(in), optional :: weights(:)
    integer, intent(in) :: n
    if(.not.present(weights)) return
    call require(size(weights)==n,'tree score weight length mismatch')
    call require(all(ieee_is_finite(weights)),'tree score weights must be finite')
  end subroutine

  ! Sparse traversal follows sklearn 1.6.1 tree/_tree.pyx (BSD-3-Clause).
  ! Backward row scans preserve last-stored duplicates without feature buffers.
  real(dp) function csr_tree_value(value)result(cast)
    real(dp),intent(in)::value
    real(dp)::limit
    cast=value
    if(.not.ieee_is_finite(value))return
    limit=real(huge(0._real32),dp)
    if(abs(value)>=limit+real(spacing(huge(0._real32)),dp)/2)then
      cast=sign(ieee_value(0._dp,ieee_positive_inf),value)
    else if(abs(value)>limit)then
      cast=sign(limit,value)
    else
      cast=real(real(value,real32),dp)
    end if
  end function
  function prepare_tree_queries(x)result(z)
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z
    integer::i,k,first,last,dest,start
    ! SciPy real64->float32 CSR astype coalesces duplicates after casting.
    ! Reuse the SciPy-compatible stored-column sort, with float32 additions.
    call x%validate();z=x
    do k=1,size(z%data)
      z%data(k)=csr_tree_value(z%data(k))
    end do
    z=svm_sorted(z);dest=1
    do i=1,x%n_rows
      first=z%indptr(i);last=z%indptr(i+1)-1;z%indptr(i)=dest;start=dest
      do k=first,last
        if(dest>start)then
          if(z%indices(dest-1)==z%indices(k))then
            z%data(dest-1)=csr_tree_value(ieee_difference(z%data(dest-1),-z%data(k)));cycle
          end if
        end if
        z%indices(dest)=z%indices(k);z%data(dest)=z%data(k);dest=dest+1
      end do
    end do
    z%indptr(x%n_rows+1)=dest;z%indices=z%indices(:dest-1);z%data=z%data(:dest-1)
  end function
  subroutine check_tree_queries_csr(self,x)
    class(tree_storage),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer::k
    call require(allocated(self%nodes_),'decision tree is not fitted')
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols==self%n_features_in_,'tree query feature shape mismatch')
    do k=1,size(x%data)
      call require(ieee_is_finite(csr_tree_value(x%data(k))),'sparse tree queries must be finite after float32 conversion')
    end do
  end subroutine
  subroutine check_tree_prediction_csr(self,x,check_input)
    class(tree_storage),intent(in)::self
    type(csr_matrix),intent(in)::x
    logical,optional,intent(in)::check_input
    logical::validate
    validate=.true.;if(present(check_input))validate=check_input
    if(validate)then
      call check_tree_queries_csr(self,x)
    else
      call require(allocated(self%nodes_),'decision tree is not fitted')
      call x%validate()
      call require(x%n_cols==self%n_features_in_,'tree query feature shape mismatch')
    end if
  end subroutine
  integer function csr_tree_child(self,node,x,row)result(child)
    class(tree_storage),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::node,row
    integer::k
    real(dp)::value
    value=0
    do k=x%indptr(row+1)-1,x%indptr(row),-1
      if(x%indices(k)/=self%nodes_(node)%feature)cycle
      value=csr_tree_value(x%data(k));exit
    end do
    child=self%nodes_(node)%right
    ! Unchecked sparse NaNs go right, independently of missing_go_left.
    if(tree_less_equal(value,self%nodes_(node)%threshold))child=self%nodes_(node)%left
  end function

  function tree_apply_csr(self,x,check_input) result(leaves)
    class(tree_storage), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    logical,optional,intent(in)::check_input
    integer :: leaves(x%n_rows),i,node,f,j
    real(dp) :: value
    type(csr_matrix)::query
    logical::validate
    call check_tree_prediction_csr(self,x,check_input)
    validate=.true.;if(present(check_input))validate=check_input
    if(validate)then
      query=prepare_tree_queries(x);call check_tree_queries_csr(self,query)
    end if
    do i=1,x%n_rows
      node=1
      do while(self%nodes_(node)%left>0)
        if(validate)then
          node=csr_tree_child(self,node,query,i)
        else
          node=csr_tree_child(self,node,x,i)
        end if
      end do
      leaves(i)=node
    end do
  end function
  function tree_decision_path_csr(self,x,check_input) result(indicator)
    class(tree_storage), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    logical,optional,intent(in)::check_input
    type(csr_matrix) :: indicator
    integer :: i,node,k
    integer(int64) :: stored
    type(csr_matrix)::query
    logical::validate
    call check_tree_prediction_csr(self,x,check_input)
    validate=.true.;if(present(check_input))validate=check_input
    if(validate)then
      query=prepare_tree_queries(x);call check_tree_queries_csr(self,query)
    end if
    call require(x%n_rows<huge(1),'tree decision-path row count exceeds integer range')
    indicator%n_rows=x%n_rows;indicator%n_cols=self%node_count_
    allocate(indicator%indptr(x%n_rows+1));indicator%indptr(1)=1;stored=1
    do i=1,x%n_rows
      node=1
      do
        stored=stored+1
        call require(stored<=int(huge(1),int64),'tree decision-path stored count exceeds integer range')
        if(self%nodes_(node)%left==0) exit
        if(validate)then
          node=csr_tree_child(self,node,query,i)
        else
          node=csr_tree_child(self,node,x,i)
        end if
      end do
      indicator%indptr(i+1)=int(stored)
    end do
    allocate(indicator%indices(int(stored)-1),indicator%data(int(stored)-1));indicator%data=1
    do i=1,x%n_rows
      node=1;k=indicator%indptr(i)
      do
        indicator%indices(k)=node;k=k+1
        if(self%nodes_(node)%left==0) exit
        if(validate)then
          node=csr_tree_child(self,node,query,i)
        else
          node=csr_tree_child(self,node,x,i)
        end if
      end do
    end do
    call indicator%validate()
  end function
  function classifier_proba_csr(self,x,check_input) result(prob)
    class(decision_tree_classifier), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    logical,optional,intent(in)::check_input
    real(dp), allocatable :: prob(:,:)
    integer :: leaves(x%n_rows),i
    call require(self%n_outputs_==1,'joint classification probabilities require predict_proba_multi')
    leaves=self%apply(x,check_input); allocate(prob(x%n_rows,size(self%classes_)))
    do i=1,x%n_rows
      prob(i,:)=self%nodes_(leaves(i))%probability
    end do
  end function
  function classifier_predict_csr(self,x,check_input) result(y)
    class(decision_tree_classifier), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    logical,optional,intent(in)::check_input
    integer :: y(x%n_rows),i
    real(dp), allocatable :: prob(:,:)
    call require(self%n_outputs_==1,'joint classification prediction requires predict_multi')
    prob=self%predict_proba(x,check_input)
    do i=1,size(y)
      if(self%weighted_fit_) then
        y(i)=self%classes_(ieee_argmax(prob(i,:)))
      else
        y(i)=self%classes_(maxloc(prob(i,:),dim=1))
      end if
    end do
  end function
  function classifier_proba_multi_csr(self,x,check_input)result(prob)
    class(decision_tree_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    logical,optional,intent(in)::check_input
    type(tree_probability),allocatable::prob(:)
    integer::leaves(x%n_rows),i,k,first,last
    leaves=self%apply(x,check_input);allocate(prob(self%n_outputs_))
    do k=1,self%n_outputs_
      allocate(prob(k)%values(x%n_rows,self%n_classes_(k)))
      first=self%class_offsets_(k);last=self%class_offsets_(k+1)-1
      do i=1,x%n_rows
        if(self%n_outputs_==1)then
          prob(k)%values(i,:)=self%nodes_(leaves(i))%probability
        else
          prob(k)%values(i,:)=self%nodes_(leaves(i))%values(first:last)
        end if
      end do
    end do
  end function
  function classifier_predict_multi_csr(self,x,check_input)result(y)
    class(decision_tree_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    logical,optional,intent(in)::check_input
    integer,allocatable::y(:,:)
    type(tree_probability),allocatable::prob(:)
    integer::i,k
    prob=self%predict_proba_multi(x,check_input);allocate(y(x%n_rows,self%n_outputs_))
    do k=1,self%n_outputs_
      do i=1,x%n_rows
        y(i,k)=self%classes_multi_(k)%values(ieee_argmax(prob(k)%values(i,:)))
      end do
    end do
  end function
  function regressor_predict_csr(self,x,check_input) result(y)
    class(decision_tree_regressor), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    logical,optional,intent(in)::check_input
    real(dp) :: y(x%n_rows)
    integer :: leaves(x%n_rows),i
    call require(self%n_outputs_==1,'joint tree prediction requires predict_multi')
    leaves=self%apply(x,check_input)
    do i=1,size(y)
      y(i)=self%nodes_(leaves(i))%value
    end do
  end function
  function regressor_predict_multi_csr(self,x,check_input)result(y)
    class(decision_tree_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    logical,optional,intent(in)::check_input
    real(dp),allocatable::y(:,:)
    integer::leaves(x%n_rows),i
    leaves=self%apply(x,check_input);allocate(y(x%n_rows,self%n_outputs_))
    do i=1,x%n_rows
      if(self%n_outputs_==1)then
        y(i,1)=self%nodes_(leaves(i))%value
      else
        y(i,:)=self%nodes_(leaves(i))%values
      end if
    end do
  end function
  real(dp) function classifier_score_csr(self,x,y,sample_weight) result(v)
    class(decision_tree_classifier), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    integer, allocatable :: predicted(:)
    real(dp) :: mass
    predicted=self%predict(x)
    call require(size(y)==size(predicted),'tree score target length mismatch')
    call check_score_weights(sample_weight,size(y))
    if(present(sample_weight)) then
      mass=ieee_total(sample_weight)
      if(.not.ieee_is_nan(mass)) call require(mass/=0,'tree score weights must have a nonzero sum')
      v=ieee_mean(merge(1._dp,0._dp,y==predicted),sample_weight)
    else
      v=accuracy_score(y,predicted)
    end if
  end function
  real(dp)function classifier_score_multi_csr(self,x,y,sample_weight)result(value)
    class(decision_tree_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=accuracy_score(y,self%predict_multi(x),sample_weight=sample_weight)
  end function
  real(dp) function regressor_score_csr(self,x,y,sample_weight) result(v)
    class(decision_tree_regressor), intent(in) :: self
    real(dp), intent(in) :: y(:)
    type(csr_matrix),intent(in)::x
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable :: predicted(:),numerators(:),denominators(:)
    real(dp) :: center,num,den,mass
    integer :: i
    predicted=self%predict(x)
    call require(size(y)==size(predicted),'tree score target length mismatch')
    call require(all(ieee_is_finite(y)),'tree regression score targets must be finite')
    call require(all(ieee_is_finite(predicted)),'tree regression score predictions must be finite')
    call check_score_weights(sample_weight,size(y))
    if(size(y)<2) then
      v=ieee_value(0._dp,ieee_quiet_nan); return
    end if
    if(present(sample_weight)) then
      mass=ieee_total(sample_weight)
      if(.not.ieee_is_nan(mass)) call require(mass/=0,'tree score weights must have a nonzero sum')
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
  real(dp)function regressor_score_multi_csr(self,x,y,sample_weight)result(value)
    class(decision_tree_regressor),intent(in)::self
    real(dp),intent(in)::y(:,:)
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    value=r2_score(y,self%predict_multi(x),sample_weight=sample_weight)
  end function

  function prepare_tree_training_csc(x,n)result(design)
    type(csc_matrix),intent(in)::x
    integer,intent(in)::n
    type(csc_matrix)::design
    type(csr_matrix)::view,canonical
    integer::active
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'sparse tree training must be nonempty')
    call require(x%n_rows==n,'X and y sample counts differ')
    active=x%nnz();view%n_rows=x%n_cols;view%n_cols=x%n_rows
    view%indptr=x%indptr;view%indices=x%indices(:active);view%data=x%data(:active)
    canonical=prepare_tree_queries(view)
    call require(all(ieee_is_finite(canonical%data)),'sparse tree training must be finite after float32 conversion')
    design%n_rows=x%n_rows;design%n_cols=x%n_cols
    call move_alloc(canonical%indptr,design%indptr);call move_alloc(canonical%indices,design%indices)
    call move_alloc(canonical%data,design%data)
  end function
  subroutine classifier_fit_csc_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csc_matrix)::design
    real(dp),allocatable::dummy(:,:),weights(:)
    integer,allocatable::flat(:)
    integer::nf
    call require(size(y,2)>0,'classification targets require at least one output')
    design=prepare_tree_training_csc(x,size(y,1));allocate(dummy(0,x%n_cols))
    call require(any(self%criterion==['gini    ','entropy ','log_loss']),'unknown tree criterion')
    call prepare_class_labels(self,y,flat);weights=classification_weights(self,y,sample_weight)
    nf=self%feature_control_%resolve(self%max_features,x%n_cols,.false.)
    select type(self)
    class is(extra_tree_classifier)
      self%random_thresholds=.true.;nf=self%feature_control_%resolve(self%max_features,x%n_cols,.true.)
    end select
    call build_weighted_tree(self,dummy,real(y(:,1),dp),flat,self%criterion,weights,nf, &
      class_targets=y,class_offsets=self%class_offsets_,expanded_class_weight=.true.,check_input=.false.,sparse_design=design,random_stream=random_state)
  end subroutine
  subroutine regressor_fit_csc_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(csc_matrix)::design
    real(dp),allocatable::dummy(:,:),weights(:)
    call require(size(y,2)>0,'regression targets require at least one output')
    design=prepare_tree_training_csc(x,size(y,1));allocate(dummy(0,x%n_cols))
    weights=spread(1._dp,1,size(y,1));if(present(sample_weight))weights=sample_weight
    select type(self)
    class is(extra_tree_regressor);self%random_thresholds=.true.
    end select
    call build_weighted_tree(self,dummy,y(:,1),[integer::],self%criterion,weights, &
      targets=y,check_input=.false.,sparse_design=design,random_stream=random_state)
  end subroutine
  subroutine classifier_fit_csc_single(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call classifier_fit_csc_multi(self,x,reshape(y,[size(y),1]),sample_weight,random_state=random_state)
  end subroutine
  subroutine classifier_fit_csr_single(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call classifier_fit_csc_single(self,csc_from_csr(x),y,sample_weight,random_state=random_state)
  end subroutine
  subroutine classifier_fit_csr_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_classifier),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call classifier_fit_csc_multi(self,csc_from_csr(x),y,sample_weight,random_state=random_state)
  end subroutine
  function classifier_pruning_csr_single(self,x,y,sample_weight,random_state)result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(tree_pruning_path)::path
    class(decision_tree_classifier),allocatable::copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function
  function classifier_pruning_csr_multi(self,x,y,sample_weight,random_state)result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(tree_pruning_path)::path
    class(decision_tree_classifier),allocatable::copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function
  function classifier_pruning_csc_single(self,x,y,sample_weight,random_state)result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(tree_pruning_path)::path
    class(decision_tree_classifier),allocatable::copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function
  function classifier_pruning_csc_multi(self,x,y,sample_weight,random_state)result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_classifier),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(tree_pruning_path)::path
    class(decision_tree_classifier),allocatable::copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function
  subroutine regressor_fit_csc_single(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call regressor_fit_csc_multi(self,x,reshape(y,[size(y),1]),sample_weight,random_state=random_state)
  end subroutine
  subroutine regressor_fit_csr_single(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call regressor_fit_csc_single(self,csc_from_csr(x),y,sample_weight,random_state=random_state)
  end subroutine
  subroutine regressor_fit_csr_multi(self,x,y,sample_weight,random_state)
    type(legacy_random_state),optional,intent(inout)::random_state
    class(decision_tree_regressor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call regressor_fit_csc_multi(self,csc_from_csr(x),y,sample_weight,random_state=random_state)
  end subroutine
  function regressor_pruning_csr_single(self,x,y,sample_weight,random_state)result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(tree_pruning_path)::path
    class(decision_tree_regressor),allocatable::copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function
  function regressor_pruning_csr_multi(self,x,y,sample_weight,random_state)result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_regressor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(tree_pruning_path)::path
    class(decision_tree_regressor),allocatable::copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function
  function regressor_pruning_csc_single(self,x,y,sample_weight,random_state)result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(tree_pruning_path)::path
    class(decision_tree_regressor),allocatable::copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function
  function regressor_pruning_csc_multi(self,x,y,sample_weight,random_state)result(path)
    type(legacy_random_state),optional,intent(in)::random_state
    type(legacy_random_state)::local_stream
    class(decision_tree_regressor),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(tree_pruning_path)::path
    class(decision_tree_regressor),allocatable::copied
    allocate(copied,source=self);copied%ccp_alpha=0
    if(present(random_state))then
      local_stream=random_state
      call copied%fit(x,y,sample_weight,random_state=local_stream)
    else
      call copied%fit(x,y,sample_weight)
    end if
    path=fitted_pruning_path(copied)
  end function


  ! Forests normalize CSC once and pass their already expanded bootstrap weights.
  subroutine fit_forest_classifier_csc(self,x,y,w)
    class(decision_tree_classifier),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:,:)
    real(dp),intent(in)::w(:)
    integer,allocatable::flat(:)
    real(dp),allocatable::dummy(:,:)
    allocate(dummy(0,x%n_cols))
    call require(any(self%criterion==['gini    ','entropy ','log_loss']),'unknown tree criterion')
    call prepare_class_labels(self,y,flat)
    call build_weighted_tree(self,dummy,real(y(:,1),dp),flat,self%criterion,w, &
      class_targets=y,class_offsets=self%class_offsets_,forest_input=.true.,check_input=.false.,sparse_design=x)
  end subroutine
  subroutine fit_forest_regressor_csc(self,x,y,w)
    class(decision_tree_regressor),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),w(:)
    real(dp),allocatable::dummy(:,:)
    allocate(dummy(0,x%n_cols));call require(size(y,2)>0,'forest tree targets require at least one output')
    call build_weighted_tree(self,dummy,y(:,1),[integer::],self%criterion,w, &
      targets=y,forest_input=.true.,check_input=.false.,sparse_design=x)
  end subroutine


  ! Buffer lifecycle follows sklearn 1.6.1 tree/_tree.pyx (BSD-3-Clause).
  subroutine resize_tree_nodes(self,capacity)
    class(tree_storage),intent(inout)::self
    integer,intent(in)::capacity
    type(tree_node),allocatable::previous(:)
    integer::i
    call require(capacity>=self%node_count_.and.capacity>0,'invalid tree node storage capacity')
    if(size(self%nodes_)==capacity)return
    call move_alloc(self%nodes_,previous);allocate(self%nodes_(capacity))
    ! Intrinsic assignment retains all scalar state and independently owned
    ! probability/multioutput arrays, including pruning and missing directions.
    do i=1,self%node_count_
      self%nodes_(i)=previous(i)
    end do
  end subroutine


  ! sklearn 1.6.1 tree/_classes.py predict_log_proba (BSD-3-Clause).
  ! Quiet domain handling keeps the native checked/trapping build usable.
  subroutine tree_log_probabilities(values)
    real(dp),intent(inout)::values(:,:)
    integer::i,j
    do j=1,size(values,2)
      do i=1,size(values,1)
        if(ieee_is_nan(values(i,j)))then
          values(i,j)=ieee_value(0._dp,ieee_quiet_nan)
        else if(values(i,j)==0)then
          values(i,j)=ieee_value(0._dp,ieee_negative_inf)
        else if(values(i,j)>0)then
          values(i,j)=log(values(i,j))
        else
          values(i,j)=ieee_value(0._dp,ieee_quiet_nan)
        end if
      end do
    end do
  end subroutine
  function classifier_log_proba(self,x)result(prob)
    class(decision_tree_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::prob(:,:)
    prob=self%predict_proba(x)
    call tree_log_probabilities(prob)
  end function
  function classifier_log_proba_multi(self,x)result(prob)
    class(decision_tree_classifier),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(tree_probability),allocatable::prob(:)
    integer::k
    prob=self%predict_proba_multi(x)
    do k=1,size(prob)
      call tree_log_probabilities(prob(k)%values)
    end do
  end function
  function classifier_log_proba_csr(self,x)result(prob)
    class(decision_tree_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::prob(:,:)
    prob=self%predict_proba(x)
    call tree_log_probabilities(prob)
  end function
  function classifier_log_proba_multi_csr(self,x)result(prob)
    class(decision_tree_classifier),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(tree_probability),allocatable::prob(:)
    integer::k
    prob=self%predict_proba_multi(x)
    do k=1,size(prob)
      call tree_log_probabilities(prob(k)%values)
    end do
  end function

end module
