! Histogram gradient boosting, sklearn 1.6.1 reference algorithms.
! Retained BSD-3-Clause attribution: THIRD_PARTY_NOTICES.md.
module sklearn_hist_gradient_boosting
  use sklearn_common, only: dp,require,label_index,sigmoid,logsumexp
  use sklearn_resampling, only: index_split,shuffle_split,stratified_shuffle_split,resample
  use sklearn_metrics, only: r2_score,accuracy_score,balanced_accuracy_score,mean_squared_error, &
    root_mean_squared_error,mean_absolute_error,median_absolute_error,mean_absolute_percentage_error, &
    explained_variance_score,max_error,mean_squared_log_error,root_mean_squared_log_error, &
    mean_poisson_deviance,mean_gamma_deviance,log_loss,roc_auc_score
  use sklearn_histogram_binning
  use sklearn_histogram_tree
  use sklearn_legacy_rng, only: legacy_random_state,seed_legacy_uint32
  use sklearn_pcg64_rng, only: pcg64_random_state
  use sklearn_feature_sets, only: feature_index_set
  use sklearn_ieee_math, only: ieee_difference,ieee_product,ieee_total,ieee_quotient
  use, intrinsic :: iso_fortran_env, only: real32,int16,int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_positive_inf,ieee_quiet_nan
  implicit none
  private
  public :: hist_gradient_boosting_regressor,hist_gradient_boosting_classifier,histogram_feature_group,reset_hist_boosting_fit
  type, abstract :: histogram_boosting
    integer :: max_iter=100,max_leaf_nodes=31,max_depth=0,min_samples_leaf=20,max_bins=255,random_state=0
    integer :: validation_count=0
    real(dp) :: validation_fraction=.1_dp
    integer :: n_iter_no_change=10,n_iter_=0,n_features_in_=0,n_trees_per_iteration_=0,n_classes_=0
    real(dp) :: learning_rate=.1_dp,l2_regularization=0,tol=1.e-7_dp,max_features=1._dp
    logical :: warm_start=.false.,early_stopping=.false.,early_stopped_=.false.
    logical :: do_early_stopping_=.false.
    character(24) :: early_stopping_mode='explicit'
    character(48) :: scoring='loss'
    integer, allocatable :: monotonic_cst(:),categorical_indices(:)
    logical, allocatable :: categorical_features(:),is_categorical_(:)
    character(24) :: interaction_cst='none'
    type(histogram_feature_group), allocatable :: interaction_groups(:)
    type(histogram_bin_mapper) :: bin_mapper_
    type(histogram_tree), allocatable :: predictors_(:,:)
    real(dp), allocatable :: baseline_prediction_(:),train_score_(:),validation_score_(:)
    character(24), private :: loss_=''
    real(dp), private :: quantile_=.5_dp
    integer(int64), private :: bin_seed_=0
    type(pcg64_random_state), private :: feature_rng_
    logical, private :: fitted_with_sample_weight_=.false.
    character(48), private :: scoring_=''
    type(histogram_thresholds), allocatable, private :: categories_(:)
    integer, allocatable, private :: feature_order_(:)
    integer(int64), allocatable, private :: known_cat_bits_(:,:)
  contains
    procedure :: raw_predict=>boost_raw
    procedure :: staged_raw_predict=>boost_staged_raw
    procedure :: compute_partial_dependence_recursion=>boost_partial_dependence
  end type
  type, extends(histogram_boosting) :: hist_gradient_boosting_regressor
    character(24) :: loss='squared_error'
    real(dp) :: quantile=.5_dp
  contains
    procedure :: fit=>regressor_fit
    procedure :: predict=>regressor_predict
    procedure :: staged_predict=>regressor_staged
    procedure :: score=>regressor_score
  end type
  type, extends(histogram_boosting) :: hist_gradient_boosting_classifier
    character(24) :: loss='log_loss',class_weight='none'
    real(dp), allocatable :: class_weights(:)
    integer, allocatable :: classes_(:)
  contains
    procedure :: fit=>classifier_fit
    procedure :: predict=>classifier_predict
    procedure :: predict_proba=>classifier_proba
    procedure :: decision_function=>boost_decision
    procedure :: staged_predict=>classifier_staged
    procedure :: staged_predict_proba=>classifier_staged_proba
    procedure :: score=>classifier_score
  end type
contains
  subroutine copy_hist_constructor(source,target)
    class(histogram_boosting),intent(in)::source
    class(histogram_boosting),intent(inout)::target
    target%max_iter=source%max_iter;target%max_leaf_nodes=source%max_leaf_nodes;target%max_depth=source%max_depth
    target%min_samples_leaf=source%min_samples_leaf;target%max_bins=source%max_bins;target%random_state=source%random_state
    target%validation_count=source%validation_count;target%validation_fraction=source%validation_fraction
    target%n_iter_no_change=source%n_iter_no_change;target%learning_rate=source%learning_rate
    target%l2_regularization=source%l2_regularization;target%tol=source%tol;target%max_features=source%max_features
    target%warm_start=source%warm_start;target%early_stopping=source%early_stopping
    target%early_stopping_mode=source%early_stopping_mode;target%scoring=source%scoring
    target%interaction_cst=source%interaction_cst
    if(allocated(source%monotonic_cst))target%monotonic_cst=source%monotonic_cst
    if(allocated(source%categorical_indices))target%categorical_indices=source%categorical_indices
    if(allocated(source%categorical_features))target%categorical_features=source%categorical_features
    if(allocated(source%interaction_groups))target%interaction_groups=source%interaction_groups
  end subroutine
  subroutine reset_hist_boosting_fit(model)
    class(*),intent(inout)::model
    type(hist_gradient_boosting_regressor)::reg
    type(hist_gradient_boosting_classifier)::clf
    select type(model)
    type is(hist_gradient_boosting_regressor)
      call copy_hist_constructor(model,reg);reg%loss=model%loss;reg%quantile=model%quantile;model=reg
    type is(hist_gradient_boosting_classifier)
      call copy_hist_constructor(model,clf);clf%loss=model%loss;clf%class_weight=model%class_weight
      if(allocated(model%class_weights))clf%class_weights=model%class_weights
      model=clf
    end select
  end subroutine
  function encode_categories(self,x) result(encoded)
    class(histogram_boosting), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: encoded(:,:)
    integer :: i,j,f,lo,hi,mid
    encoded=x
    if(.not.allocated(self%feature_order_)) return
    encoded=x(:,self%feature_order_)
    do j=1,size(x,2)
      f=self%feature_order_(j)
      if(.not.self%is_categorical_(f)) cycle
      do i=1,size(x,1)
        encoded(i,j)=ieee_value(0._dp,ieee_quiet_nan)
        if(ieee_is_nan(x(i,f))) cycle
        if(.not.ieee_is_finite(x(i,f))) then
          call require(.false.,'HistGradientBoosting categorical values must be finite or NaN');return
        end if
        lo=1;hi=size(self%categories_(f)%values)
        do while(lo<=hi)
          mid=lo+(hi-lo)/2
          if(x(i,f)==self%categories_(f)%values(mid)) then
            encoded(i,j)=real(mid-1,dp);exit
          else if(x(i,f)<self%categories_(f)%values(mid)) then
            hi=mid-1
          else
            lo=mid+1
          end if
        end do
      end do
    end do
  end function
  function fit_categories(self,x) result(encoded)
    class(histogram_boosting), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: encoded(:,:),values(:),unique(:)
    integer, allocatable :: order(:),features(:)
    integer :: p,j,k,used
    p=size(x,2);features=[(j,j=1,p)]
    if(allocated(self%is_categorical_)) deallocate(self%is_categorical_)
    allocate(self%is_categorical_(p));self%is_categorical_=.false.
    call require(.not.(allocated(self%categorical_indices).and.allocated(self%categorical_features)), &
      'HistGradientBoosting categorical indices and mask are mutually exclusive')
    if(allocated(self%categorical_features)) then
      if(size(self%categorical_features)>0) then
        call require(size(self%categorical_features)==p,'HistGradientBoosting categorical mask width mismatch')
        self%is_categorical_=self%categorical_features
      end if
    end if
    if(allocated(self%categorical_indices)) then
      call require(all(self%categorical_indices>=1).and.all(self%categorical_indices<=p), &
        'HistGradientBoosting categorical indices must be in 1..n_features')
      do j=1,size(self%categorical_indices)
        self%is_categorical_(self%categorical_indices(j))=.true.
      end do
    end if
    self%feature_order_=[pack(features,self%is_categorical_),pack(features,.not.self%is_categorical_)]
    if(allocated(self%categories_)) deallocate(self%categories_)
    allocate(self%categories_(p))
    do j=1,p
      if(.not.self%is_categorical_(j)) cycle
      values=pack(x(:,j),.not.ieee_is_nan(x(:,j)))
      call require(all(ieee_is_finite(values)),'HistGradientBoosting categorical values must be finite or NaN')
      order=histogram_argsort(values);values=values(order)
      if(allocated(unique)) deallocate(unique)
      allocate(unique(size(values)));used=0
      do k=1,size(values)
        if(k>1) then
          if(values(k)==values(k-1)) cycle
        end if
        used=used+1;unique(used)=values(k)
      end do
      call require(used<=self%max_bins,'HistGradientBoosting categorical cardinality exceeds max_bins')
      self%categories_(j)%values=unique(:used)
    end do
    encoded=encode_categories(self,x)
  end function
  subroutine check_features(x,width)
    real(dp), intent(in) :: x(:,:)
    integer, optional, intent(in) :: width
    call require(size(x,1)>0.and.size(x,2)>0,'HistGradientBoosting X must be nonempty')
    if(present(width)) call require(size(x,2)==width,'HistGradientBoosting feature width mismatch')
    ! Numeric histograms accept NaN and +/-infinity, as in sklearn.
  end subroutine
  subroutine controls(self,p)
    class(histogram_boosting), intent(in) :: self
    integer, intent(in) :: p
    call require(self%early_stopping_mode=='explicit'.or.self%early_stopping_mode=='auto', &
      'HistGradientBoosting early_stopping_mode must be explicit or auto')
    call require(ieee_is_finite(self%max_features),'HistGradientBoosting max_features must be finite')
    call require(self%max_features>0.and.self%max_features<=1,'HistGradientBoosting max_features must be in (0,1]')
    call require(ieee_is_finite(self%validation_fraction),'HistGradientBoosting validation_fraction must be finite')
    call require(self%validation_fraction>=0.and.self%validation_fraction<1, &
      'HistGradientBoosting validation_fraction must be in [0,1)')
    call require(self%validation_count>=0,'HistGradientBoosting validation_count must be nonnegative')
    call require(self%max_iter>0,'HistGradientBoosting max_iter must be positive')
    call require(self%max_leaf_nodes==0.or.self%max_leaf_nodes>=2,'HistGradientBoosting invalid max_leaf_nodes')
    call require(self%max_depth>=0,'HistGradientBoosting max_depth must be nonnegative')
    call require(self%min_samples_leaf>0,'HistGradientBoosting invalid min_samples_leaf')
    call require(self%max_bins>=2.and.self%max_bins<=255,'HistGradientBoosting max_bins must be in [2,255]')
    call require(ieee_is_finite(self%learning_rate),'HistGradientBoosting learning_rate must be finite')
    call require(self%learning_rate>0,'HistGradientBoosting learning_rate must be positive')
    call require(ieee_is_finite(self%l2_regularization),'HistGradientBoosting regularization must be finite')
    call require(self%l2_regularization>=0,'HistGradientBoosting regularization must be nonnegative')
    call require(ieee_is_finite(self%tol),'HistGradientBoosting tol must be finite')
    call require(self%tol>=0,'HistGradientBoosting tol must be nonnegative')
    call require(self%n_iter_no_change>0,'HistGradientBoosting n_iter_no_change must be positive')
    call require(self%random_state>=0,'HistGradientBoosting random_state must be nonnegative')
    if(allocated(self%monotonic_cst)) then
      call require(size(self%monotonic_cst)==p,'HistGradientBoosting monotonic constraint width mismatch')
      call require(all(self%monotonic_cst>=-1).and.all(self%monotonic_cst<=1), &
        'HistGradientBoosting monotonic constraints must be -1,0,1')
    end if
  end subroutine
  function resolve_interactions(self,p,sets) result(groups)
    class(histogram_boosting), intent(in) :: self
    integer, intent(in) :: p
    type(histogram_feature_group), allocatable :: groups(:),supplied(:)
    type(feature_index_set), allocatable, intent(out) :: sets(:)
    type(feature_index_set), allocatable :: supplied_sets(:)
    type(feature_index_set) :: all_features,combined,rest
    integer, allocatable :: remainder(:)
    integer :: i,j,k,n
    call require(self%interaction_cst=='none'.or.self%interaction_cst=='no_interactions'.or. &
      self%interaction_cst=='pairwise','HistGradientBoosting invalid interaction_cst')
    if(allocated(self%interaction_groups)) then
      supplied=self%interaction_groups
    else
      select case(self%interaction_cst)
      case('none')
        allocate(groups(0),sets(0));return
      case('no_interactions')
        allocate(supplied(p))
        do i=1,p
          supplied(i)%features=[i]
        end do
      case('pairwise')
        call require(int(p,int64)*(int(p,int64)-1)/2<huge(1), &
          'HistGradientBoosting interaction group count exceeds integer capacity')
        allocate(supplied(int(int(p,int64)*(int(p,int64)-1)/2)));k=0
        do i=1,p
          do j=i+1,p
            k=k+1;supplied(k)%features=[i,j]
          end do
        end do
      end select
    end if
    allocate(supplied_sets(size(supplied)))
    do i=1,size(supplied)
      if(.not.allocated(supplied(i)%features)) allocate(supplied(i)%features(0))
      call require(all(supplied(i)%features>=1).and.all(supplied(i)%features<=p), &
        'HistGradientBoosting interaction feature must be in [1,n_features]')
      do j=1,size(supplied(i)%features)
        call supplied_sets(i)%add(supplied(i)%features(j)-1)
      end do
      call combined%update(supplied_sets(i))
    end do
    do i=0,p-1
      call all_features%add(i)
    end do
    rest=all_features%difference(combined);remainder=rest%values()
    n=size(supplied)
    allocate(groups(n+merge(1,0,size(remainder)>0)),sets(n+merge(1,0,size(remainder)>0)))
    groups(:n)=supplied;sets(:n)=supplied_sets
    if(size(remainder)>0) then
      groups(n+1)%features=remainder+1;sets(n+1)=rest
    end if
  end function
  function weights(n,sample_weight) result(w)
    integer, intent(in) :: n
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp) :: w(n)
    w=1
    if(present(sample_weight)) then
      call require(size(sample_weight)==n,'HistGradientBoosting weight count mismatch')
      call require(all(ieee_is_finite(sample_weight)),'HistGradientBoosting weights must be finite')
      call require(all(sample_weight>=0),'HistGradientBoosting weights must be nonnegative')
      w=sample_weight
    end if
    call require(ieee_is_finite(ieee_total(w)),'HistGradientBoosting weight sum overflow')
    call require(sum(w)>0,'HistGradientBoosting requires positive total weight')
  end function
  real(dp) function baseline_sum(a) result(total)
    real(dp), intent(in) :: a(:)
    integer :: start
    total=0
    ! NumPy's outer reduction buffers contiguous input in 8192-element chunks.
    do start=1,size(a),8192
      total=ieee_difference(total,-baseline_pairwise(a(start:min(start+8191,size(a)))))
    end do
  end function
  recursive real(dp) function baseline_pairwise(a) result(total)
    ! NumPy 2.2.6's contiguous float64 reduction, including zero-mask entries.
    ! Pairwise order matters for balanced-class prior ties (retained BSD notice).
    real(dp), intent(in) :: a(:)
    real(dp) :: part(8),left,right
    integer :: n,i,j,whole,split
    n=size(a);total=-0._dp
    if(n<8) then
      do i=1,n
        total=ieee_difference(total,-a(i))
      end do
    else if(n<=128) then
      part=a(:8);whole=n-mod(n,8)
      do i=9,whole,8
        do j=1,8
          part(j)=ieee_difference(part(j),-a(i+j-1))
        end do
      end do
      left=ieee_difference(ieee_difference(part(1),-part(2)),-ieee_difference(part(3),-part(4)))
      right=ieee_difference(ieee_difference(part(5),-part(6)),-ieee_difference(part(7),-part(8)))
      total=ieee_difference(left,-right)
      do i=whole+1,n
        total=ieee_difference(total,-a(i))
      end do
    else
      split=n/2;split=split-mod(split,8)
      total=ieee_difference(baseline_pairwise(a(:split)),-baseline_pairwise(a(split+1:)))
    end if
    if(.not.ieee_is_nan(total)) then
      if(total==0) total=0._dp
    end if
  end function
  real(dp) function weighted_mean(y,w) result(mean)
    real(dp), intent(in) :: y(:),w(:)
    real(dp) :: products(size(y))
    integer :: i
    do i=1,size(y)
      products(i)=ieee_product(y(i),w(i))
    end do
    mean=ieee_quotient(baseline_sum(products),baseline_sum(w))
    call require(ieee_is_finite(mean),'HistGradientBoosting baseline exceeds finite working range')
  end function
  real(dp) function percentile(y,w,q,weighted,median) result(value)
    real(dp), intent(in) :: y(:),w(:),q
    logical, intent(in) :: weighted,median
    integer, allocatable :: order(:)
    real(dp), allocatable :: cumulative(:)
    real(dp) :: position,fraction,difference,target
    integer :: j,a,b,n
    n=size(y);order=histogram_argsort(y)
    if(weighted) then
      allocate(cumulative(n));cumulative(1)=w(order(1))
      do j=2,n
        cumulative(j)=cumulative(j-1)+w(order(j))
      end do
      target=q*cumulative(n);j=1
      do while(j<n)
        if(target==0) then
          if(cumulative(j)>0) exit
        else
          if(cumulative(j)>=target) exit
        end if
        j=j+1
      end do
      value=y(order(j))
    else if(median) then
      a=(n+1)/2;b=n/2+1;value=y(order(a))
      if(a/=b) value=.5_dp*ieee_difference(y(order(a)),-y(order(b)))
    else
      position=(n-1)*((100*q)/100);a=floor(position)+1;b=min(n,a+1);fraction=position-floor(position)
      difference=ieee_difference(y(order(b)),y(order(a)))
      if(fraction>=.5_dp) then
        value=ieee_difference(y(order(b)),difference*(1-fraction))
      else
        value=y(order(a))+difference*fraction
      end if
    end if
  end function
  function binned_apply(tree,bins,missing,partition) result(ids)
    type(histogram_tree), intent(in) :: tree
    integer(int16), intent(in) :: bins(:,:)
    integer, intent(in) :: missing
    logical, optional, intent(in) :: partition
    integer :: ids(size(bins,1)),i,node,f,b
    logical :: left
    do i=1,size(bins,1)
      node=1
      do while(tree%nodes_(node)%left/=0)
        f=tree%nodes_(node)%feature;b=int(bins(i,f));left=b<=tree%nodes_(node)%bin_threshold
        if(tree%nodes_(node)%is_categorical) then
          left=histogram_category_contains(tree%nodes_(node)%left_cat_bits,b-1)
          if(present(partition)) then
            if(partition) left=histogram_category_contains(tree%nodes_(node)%partition_cat_bits,b-1)
          end if
        end if
        if(b==missing) then
          if(present(partition)) then
            if(partition.and.tree%nodes_(node)%is_categorical) then
              left=histogram_category_contains(tree%nodes_(node)%partition_cat_bits,b-1)
            else
              left=tree%nodes_(node)%missing_go_to_left
            end if
          else
            left=tree%nodes_(node)%missing_go_to_left
          end if
        end if
        if(left) then
          node=tree%nodes_(node)%left
        else
          node=tree%nodes_(node)%right
        end if
      end do
      ids(i)=node
    end do
  end function
  subroutine gradients(loss,quantile,y,raw,w,g,h)
    character(*), intent(in) :: loss
    real(dp), intent(in) :: quantile,y(:),raw(:,:),w(:)
    real(real32), intent(out) :: g(:,:),h(:,:)
    real(dp) :: gd(size(raw,1),size(raw,2)),hd(size(raw,1),size(raw,2)),prob(size(raw,2)),t,mu
    integer :: i,k,label
    do i=1,size(y)
      select case(loss)
      case('squared_error');gd(i,1)=ieee_difference(raw(i,1),y(i));hd(i,1)=1
      case('absolute_error');gd(i,1)=merge(1._dp,-1._dp,raw(i,1)>y(i));hd(i,1)=1
      case('quantile');gd(i,1)=merge(1-quantile,-quantile,raw(i,1)>y(i));hd(i,1)=1
      case('poisson')
        call require(raw(i,1)<log(huge(1._dp)),'HistGradientBoosting exponential prediction overflow')
        mu=exp(raw(i,1));gd(i,1)=mu-y(i);hd(i,1)=mu
      case('gamma')
        call require(-raw(i,1)<log(huge(1._dp)),'HistGradientBoosting exponential prediction overflow')
        t=ieee_product(y(i),exp(-raw(i,1)));gd(i,1)=1-t;hd(i,1)=t
      case('binary')
        if(raw(i,1)>=0) then
          t=exp(-raw(i,1));gd(i,1)=((1-y(i))-y(i)*t)/(1+t)
        else
          t=exp(raw(i,1));gd(i,1)=((1-y(i))*t-y(i))/(1+t)
        end if
        hd(i,1)=t/(1+t)**2
      case('multiclass')
        prob=exp(raw(i,:)-maxval(raw(i,:)));prob=prob/sum(prob);label=int(y(i))+1
        gd(i,:)=prob;gd(i,label)=gd(i,label)-1;hd(i,:)=prob*(1-prob)
      end select
      if(w(i)/=1) then
        do k=1,size(raw,2)
          gd(i,k)=ieee_product(gd(i,k),w(i));hd(i,k)=ieee_product(hd(i,k),w(i))
        end do
      end if
    end do
    call require(all(ieee_is_finite(gd)).and.all(ieee_is_finite(hd)), &
      'HistGradientBoosting nonfinite gradient or Hessian')
    call require(maxval(abs(gd))<=real(huge(1._real32),dp).and.maxval(abs(hd))<=real(huge(1._real32),dp), &
      'HistGradientBoosting gradients exceed float32 range')
    g=real(gd,real32);h=real(hd,real32)
  end subroutine
  real(dp) function source_softplus(x) result(value)
    real(dp), intent(in) :: x
    real(dp) :: t
    ! Same cutoffs as sklearn _loss.pyx log1pexp. The atanh identity computes
    ! log1p(t) without cancellation and uses only standard Fortran intrinsics.
    if(ieee_is_nan(x)) then
      value=x
    else if(x<=-37) then
      value=exp(x)
    else if(x<=-2) then
      t=exp(x);value=2*atanh(t/(2+t))
    else if(x<=18) then
      value=log(1+exp(x))
    else if(x<=33.3_dp) then
      value=x+exp(-x)
    else
      value=x
    end if
  end function
  real(dp) function score_exp(x) result(value)
    real(dp), intent(in) :: x
    if(ieee_is_nan(x)) then
      value=x
    else if(x>log(huge(1._dp))) then
      value=ieee_value(0._dp,ieee_positive_inf)
    else
      value=exp(x)
    end if
  end function
  real(dp) function loss_score(loss,quantile,y,raw,w) result(score)
    character(*), intent(in) :: loss
    real(dp), intent(in) :: quantile,y(:),raw(:,:),w(:)
    real(dp) :: values(size(y)),products(size(y)),r,difference
    integer :: i
    do i=1,size(y)
      r=raw(i,1)
      select case(loss)
      case('squared_error')
        difference=ieee_difference(r,y(i));values(i)=ieee_product(.5_dp,ieee_product(difference,difference))
      case('absolute_error');values(i)=abs(ieee_difference(r,y(i)))
      case('quantile')
        if(ieee_is_nan(r)) then
          values(i)=r
        else if(y(i)>=r) then
          values(i)=ieee_product(quantile,ieee_difference(y(i),r))
        else
          values(i)=ieee_product(1-quantile,ieee_difference(r,y(i)))
        end if
      case('poisson');values(i)=ieee_difference(score_exp(r),ieee_product(y(i),r))
      case('gamma');values(i)=ieee_difference(r,-ieee_product(y(i),score_exp(-r)))
      case('binary');values(i)=ieee_difference(source_softplus(r),ieee_product(y(i),r))
      case('multiclass')
        if(any(ieee_is_nan(raw(i,:)))) then
          values(i)=ieee_value(0._dp,ieee_quiet_nan)
        else if(any(raw(i,:)>huge(1._dp)).or.all(raw(i,:)<-huge(1._dp))) then
          values(i)=ieee_value(0._dp,ieee_quiet_nan)
        else
          values(i)=ieee_difference(logsumexp(raw(i,:)),raw(i,int(y(i))+1))
        end if
      end select
      products(i)=ieee_product(w(i),values(i))
    end do
    score=-ieee_quotient(ieee_total(products),sum(w))
  end function
  real(dp) function stopping_score(self,y,raw,w,weighted) result(score)
    class(histogram_boosting), intent(in) :: self
    real(dp), intent(in) :: y(:),raw(:,:),w(:)
    logical, intent(in) :: weighted
    real(dp), allocatable :: sw(:),prediction(:),target(:),proba(:,:)
    integer, allocatable :: labels(:),predicted(:)
    integer :: i,k
    character(48) :: name
    if(self%scoring=='loss') then
      score=loss_score(self%loss_,self%quantile_,y,raw,w);return
    end if
    name=self%scoring_
    call require(len_trim(name)>0,'HistGradientBoosting warm-start scorer was not initialized')
    if(weighted) sw=w
    target=y
    if(self%n_classes_>0) then
      allocate(labels(size(y)),predicted(size(y)))
      select type(self)
      type is(hist_gradient_boosting_classifier)
        do i=1,size(y)
          labels(i)=self%classes_(int(y(i))+1)
          k=maxloc(raw(i,:),dim=1)
          if(size(raw,2)==1) k=merge(2,1,raw(i,1)>0)
          predicted(i)=self%classes_(min(k,size(self%classes_)))
        end do
      end select
      if(name=='default') name='accuracy'
      select case(name)
      case('accuracy')
        score=accuracy_score(labels,predicted,sample_weight=sw);return
      case('balanced_accuracy')
        score=balanced_accuracy_score(labels,predicted,sample_weight=sw);return
      case('neg_log_loss')
        proba=probabilities(raw)
        score=-log_loss(labels,proba,sample_weight=sw);return
      case('roc_auc')
        call require(self%n_classes_<=2,'HistGradientBoosting roc_auc requires binary classes')
        score=roc_auc_score(labels,raw(:,1),sample_weight=sw);return
      end select
      target=real(labels,dp);prediction=real(predicted,dp)
    else
      call require(.not.any(name==[character(48)::'neg_log_loss','roc_auc']), &
        'HistGradientBoosting classification scoring requires a classifier')
      if(name=='default') name='r2'
      prediction=raw(:,1)
      if(self%loss_=='poisson'.or.self%loss_=='gamma') prediction=exp(prediction)
    end if
    select case(name)
    case('accuracy');score=accuracy_score(target,prediction,sample_weight=sw)
    case('balanced_accuracy');score=balanced_accuracy_score(target,prediction,sample_weight=sw)
    case('r2');score=r2_score(target,prediction,sample_weight=sw)
    case('explained_variance');score=explained_variance_score(target,prediction,sample_weight=sw)
    case('neg_mean_squared_error');score=-mean_squared_error(target,prediction,sample_weight=sw)
    case('neg_root_mean_squared_error');score=-root_mean_squared_error(target,prediction,sample_weight=sw)
    case('neg_mean_absolute_error');score=-mean_absolute_error(target,prediction,sample_weight=sw)
    case('neg_median_absolute_error');score=-median_absolute_error(target,prediction,sample_weight=sw)
    case('neg_mean_absolute_percentage_error');score=-mean_absolute_percentage_error(target,prediction,sample_weight=sw)
    case('max_error','neg_max_error')
      call require(.not.weighted,'HistGradientBoosting max_error scorer does not accept sample weights')
      score=-max_error(target,prediction)
    case('neg_mean_squared_log_error');score=-mean_squared_log_error(target,prediction,sample_weight=sw)
    case('neg_root_mean_squared_log_error');score=-root_mean_squared_log_error(target,prediction,sample_weight=sw)
    case('neg_mean_poisson_deviance');score=-mean_poisson_deviance(target,prediction,sample_weight=sw)
    case('neg_mean_gamma_deviance');score=-mean_gamma_deviance(target,prediction,sample_weight=sw)
    case default
      call require(.false.,'HistGradientBoosting unsupported scorer');score=0
    end select
  end function
  logical function should_stop(scores,patience,tolerance) result(stop_now)
    real(dp), intent(in) :: scores(:),tolerance
    integer, intent(in) :: patience
    real(dp) :: reference
    integer :: i,start
    stop_now=.false.;if(size(scores)<=patience) return
    start=size(scores)-patience
    stop_now=.true.;if(ieee_is_nan(scores(start))) return
    reference=ieee_difference(scores(start),-tolerance)
    do i=start+1,size(scores)
      if(ieee_is_nan(scores(i))) cycle
      if(scores(i)>reference) then
        stop_now=.false.;return
      end if
    end do
  end function
  subroutine fit_core(self,x,y,w,weighted,loss,quantile,nclasses,weighted_scores)
    class(histogram_boosting), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:),w(:),quantile
    logical, intent(in) :: weighted,weighted_scores
    character(*), intent(in) :: loss
    integer, intent(in) :: nclasses
    type(histogram_tree), allocatable :: models(:,:)
    type(histogram_feature_group), allocatable :: groups(:)
    type(feature_index_set), allocatable :: sets(:)
    type(legacy_random_state) :: rng,split_rng
    type(shuffle_split) :: splitter
    type(stratified_shuffle_split) :: stratified
    type(index_split), allocatable :: folds(:)
    integer(int16), allocatable :: bins(:,:),bins_val(:,:)
    real(real32), allocatable :: g(:,:),h(:,:)
    real(dp), allocatable :: raw(:,:),scores(:),prior(:),residual(:)
    real(dp), allocatable :: xt(:,:),yt(:),wt(:),xv(:,:),yv(:),wv(:),raw_val(:,:),validation_scores(:),encoded_x(:,:)
    integer, allocatable :: monotonic(:),ids(:),rows(:),score_rows(:)
    integer :: n,p,nt,old,stage,k,j,nhist,nvalidation,reference
    real(dp) :: mean,eps
    integer(int64) :: feature_seed
    logical :: warm,holdout
    call check_features(x);n=size(x,1);p=size(x,2);call controls(self,p)
    encoded_x=fit_categories(self,x)
    groups=resolve_interactions(self,p,sets)
    call require(size(y)==n.and.size(w)==n,'HistGradientBoosting target count mismatch')
    call require(all(ieee_is_finite(y)),'HistGradientBoosting y must be finite')
    nt=1;if(nclasses>2) nt=nclasses
    call require(int(self%max_iter,int64)*nt<huge(1),'HistGradientBoosting predictor count exceeds integer capacity')
    allocate(monotonic(p));monotonic=0;if(allocated(self%monotonic_cst)) monotonic=self%monotonic_cst
    monotonic=monotonic(self%feature_order_)
    call require(.not.any((monotonic/=0).and.self%is_categorical_(self%feature_order_)), &
      'HistGradientBoosting categorical features cannot have monotonic constraints')
    if(nclasses>2) call require(.not.allocated(self%monotonic_cst), &
      'HistGradientBoosting multiclass monotonicity is unsupported')
    warm=self%warm_start.and.allocated(self%predictors_);old=0;nhist=0
    if(warm) then
      call require(self%n_features_in_==p,'HistGradientBoosting warm-start width changed')
      call require(self%loss_==loss.and.self%n_classes_==nclasses,'HistGradientBoosting warm-start loss/classes changed')
      call require(self%max_iter>=self%n_iter_,'HistGradientBoosting warm-start iteration count decreased')
      old=self%n_iter_
    else
      call rng%seed(self%random_state)
      do
        self%bin_seed_=rng%raw_uint32();if(self%bin_seed_<4294967295_int64) exit
      end do
      do
        feature_seed=rng%raw_uint32();if(feature_seed<4294967295_int64) exit
      end do
      call self%feature_rng_%seed(feature_seed)
      self%n_features_in_=p;self%n_trees_per_iteration_=nt;self%n_classes_=nclasses
      self%loss_=loss;self%quantile_=quantile;self%n_iter_=0
    end if
    self%do_early_stopping_=self%early_stopping
    if(self%early_stopping_mode=='auto') self%do_early_stopping_=n>10000
    if(.not.warm) then
      self%scoring_=''
      if(self%do_early_stopping_.and.self%scoring/='loss') then
        call require(any(self%scoring==[character(48)::'loss','default','r2','explained_variance', &
          'neg_mean_squared_error','neg_root_mean_squared_error','neg_mean_absolute_error', &
          'neg_median_absolute_error','neg_mean_absolute_percentage_error','max_error','neg_max_error', &
          'neg_mean_squared_log_error','neg_root_mean_squared_log_error','neg_mean_poisson_deviance', &
          'neg_mean_gamma_deviance','accuracy','balanced_accuracy','neg_log_loss','roc_auc']), &
          'HistGradientBoosting unknown scoring')
        self%scoring_=self%scoring
      end if
    end if
    holdout=self%do_early_stopping_.and.(self%validation_fraction>0.or.self%validation_count>0)
    if(holdout) then
      call seed_legacy_uint32(split_rng,self%bin_seed_)
      if(nclasses>0) then
        stratified%n_splits=1;stratified%test_count=self%validation_count
        if(self%validation_count==0) stratified%test_size=self%validation_fraction
        folds=stratified%split(int(y),rng_state=split_rng)
      else
        splitter%n_splits=1;splitter%test_count=self%validation_count
        if(self%validation_count==0) splitter%test_size=self%validation_fraction
        folds=splitter%split(n,rng_state=split_rng)
      end if
      xt=encoded_x(folds(1)%train,:);yt=y(folds(1)%train);wt=w(folds(1)%train)
      xv=encoded_x(folds(1)%test,:);yv=y(folds(1)%test);wv=w(folds(1)%test)
      call require(sum(wt)>0,'HistGradientBoosting training split requires positive total weight')
      call require(sum(wv)>0,'HistGradientBoosting validation split requires positive total weight')
    else
      xt=encoded_x;yt=y;wt=w
      allocate(xv(0,p),yv(0),wv(0))
    end if
    n=size(yt);nvalidation=0
    score_rows=[(j,j=1,n)]
    if(self%do_early_stopping_.and.self%scoring/='loss'.and.n>10000) then
      call seed_legacy_uint32(split_rng,self%bin_seed_)
      if(nclasses>0) then
        score_rows=resample(n,n_samples=10000,replace=.false.,stratify=int(yt),rng_state=split_rng)
      else
        score_rows=resample(n,n_samples=10000,replace=.false.,rng_state=split_rng)
      end if
    end if
    if(.not.warm) then
      if(allocated(self%baseline_prediction_)) deallocate(self%baseline_prediction_)
      allocate(self%baseline_prediction_(nt));eps=10*epsilon(1._dp)
      if(loss=='multiclass') then
        allocate(prior(nt));eps=epsilon(1._dp)
        do k=1,nt
          prior(k)=max(eps,min(1-eps,baseline_sum(merge(wt,0._dp,int(yt)==k-1))/baseline_sum(wt)))
        end do
        mean=exp(baseline_sum(log(prior))/nt)
        self%baseline_prediction_=log(prior/mean)
      else
        select case(loss)
        case('absolute_error');mean=percentile(yt,wt,.5_dp,weighted,.true.)
        case('quantile');mean=percentile(yt,wt,quantile,weighted,.false.)
        case default
          mean=weighted_mean(yt,wt)
          if(loss=='binary') then
            mean=max(eps,min(1-eps,mean));mean=log(mean/(1-mean))
          else if(loss=='poisson'.or.loss=='gamma') then
            mean=log(max(eps,mean))
          end if
        end select
        call require(ieee_is_finite(mean),'HistGradientBoosting baseline exceeds finite working range')
        self%baseline_prediction_=mean
      end if
      if(allocated(self%train_score_)) deallocate(self%train_score_)
      allocate(self%train_score_(0))
      if(allocated(self%validation_score_)) deallocate(self%validation_score_)
      allocate(self%validation_score_(0))
    end if
    self%bin_mapper_%max_bins=self%max_bins
    self%bin_mapper_%is_categorical=self%is_categorical_(self%feature_order_)
    if(allocated(self%bin_mapper_%known_categories)) deallocate(self%bin_mapper_%known_categories)
    allocate(self%bin_mapper_%known_categories(p))
    if(allocated(self%known_cat_bits_)) deallocate(self%known_cat_bits_)
    allocate(self%known_cat_bits_(4,p));self%known_cat_bits_=0
    do j=1,p
      reference=self%feature_order_(j)
      if(.not.self%is_categorical_(reference)) cycle
      self%bin_mapper_%known_categories(j)%values=real([(k,k=0,size(self%categories_(reference)%values)-1)],dp)
      do k=0,size(self%categories_(reference)%values)-1
        self%known_cat_bits_(k/64+1,j)=ibset(self%known_cat_bits_(k/64+1,j),mod(k,64))
      end do
    end do
    call self%bin_mapper_%fit(xt,self%bin_seed_)
    bins=self%bin_mapper_%transform(xt)
    if(holdout) bins_val=self%bin_mapper_%transform(xv)
    allocate(models(self%max_iter,nt),raw(n,nt),g(n,nt),h(n,nt),scores(self%max_iter+1))
    allocate(raw_val(size(yv),nt),validation_scores(self%max_iter+1))
    raw=spread(self%baseline_prediction_,1,n)
    raw_val=spread(self%baseline_prediction_,1,size(yv))
    if(warm) then
      models(:old,:)=self%predictors_
      do stage=1,old
        do k=1,nt
          ids=binned_apply(models(stage,k),bins,self%bin_mapper_%missing_bin_)
          do j=1,n
            raw(j,k)=raw(j,k)+models(stage,k)%nodes_(ids(j))%value
          end do
          if(holdout) then
            ids=binned_apply(models(stage,k),bins_val,self%bin_mapper_%missing_bin_)
            do j=1,size(yv)
              raw_val(j,k)=raw_val(j,k)+models(stage,k)%nodes_(ids(j))%value
            end do
          end if
        end do
      end do
      nvalidation=size(self%validation_score_)
      if(nvalidation>0) validation_scores(:nvalidation)=self%validation_score_
      nhist=size(self%train_score_)
      if(nhist>0) scores(:nhist)=self%train_score_
    else if(self%do_early_stopping_) then
      nhist=1;scores(1)=stopping_score(self,yt(score_rows),raw(score_rows,:),wt(score_rows),weighted_scores)
      if(holdout) then
        nvalidation=1;validation_scores(1)=stopping_score(self,yv,raw_val,wv,weighted_scores)
      end if
    end if
    self%early_stopped_=.false.
    do stage=old+1,self%max_iter
      call gradients(loss,quantile,yt,raw,wt,g,h)
      do k=1,nt
        models(stage,k)=grow_histogram_tree(bins,g(:,k),h(:,k),self%bin_mapper_,self%min_samples_leaf, &
          self%max_leaf_nodes,self%max_depth,self%l2_regularization,self%learning_rate,monotonic,groups, &
          self%max_features,self%feature_rng_,sets)
        ids=binned_apply(models(stage,k),bins,self%bin_mapper_%missing_bin_,partition=.true.)
        if(loss=='absolute_error'.or.loss=='quantile') then
          residual=yt-raw(:,k)
          do j=1,size(models(stage,k)%nodes_)
            if(models(stage,k)%nodes_(j)%left/=0) cycle
            rows=pack([(reference,reference=1,n)],ids==j)
            mean=.5_dp;if(loss=='quantile') mean=quantile
            models(stage,k)%nodes_(j)%value=self%learning_rate* &
              percentile(residual(rows),wt(rows),mean,weighted,loss=='absolute_error')
          end do
        end if
        do j=1,n
          raw(j,k)=raw(j,k)+models(stage,k)%nodes_(ids(j))%value
        end do
        if(holdout) then
          ids=binned_apply(models(stage,k),bins_val,self%bin_mapper_%missing_bin_)
          do j=1,size(yv)
            raw_val(j,k)=raw_val(j,k)+models(stage,k)%nodes_(ids(j))%value
          end do
        end if
      end do
      self%n_iter_=stage
      if(self%do_early_stopping_) then
        nhist=nhist+1;scores(nhist)=stopping_score(self,yt(score_rows),raw(score_rows,:),wt(score_rows),weighted_scores)
        if(holdout) then
          nvalidation=nvalidation+1;validation_scores(nvalidation)=stopping_score(self,yv,raw_val,wv,weighted_scores)
          self%early_stopped_=should_stop(validation_scores(:nvalidation),self%n_iter_no_change,self%tol)
        else
          self%early_stopped_=should_stop(scores(:nhist),self%n_iter_no_change,self%tol)
        end if
        if(self%early_stopped_) exit
      end if
    end do
    self%predictors_=models(:self%n_iter_,:);self%train_score_=scores(:nhist)
    self%validation_score_=validation_scores(:nvalidation)
  end subroutine
  subroutine regressor_fit(self,x,y,sample_weight)
    class(hist_gradient_boosting_regressor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp), allocatable :: w(:)
    call check_features(x)
    call require(any(self%loss==[character(24)::'squared_error','absolute_error','poisson','gamma','quantile']), &
      'HistGradientBoostingRegressor unknown loss')
    call require(ieee_is_finite(self%quantile),'HistGradientBoosting quantile must be finite')
    call require(self%quantile>=0.and.self%quantile<=1,'HistGradientBoosting quantile must be in [0,1]')
    call require(all(ieee_is_finite(y)),'HistGradientBoosting y must be finite')
    if(self%loss=='poisson') call require(all(y>=0).and.any(y>0),'HistGradientBoosting Poisson y domain')
    if(self%loss=='gamma') call require(all(y>0),'HistGradientBoosting Gamma y domain')
    w=weights(size(x,1),sample_weight)
    if(present(sample_weight)) self%fitted_with_sample_weight_=.true.
    call fit_core(self,x,y,w,present(sample_weight),self%loss,self%quantile,0,present(sample_weight))
  end subroutine
  subroutine classifier_fit(self,x,y,sample_weight)
    class(hist_gradient_boosting_classifier), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp), allocatable :: encoded(:),w(:),cw(:)
    integer, allocatable :: classes(:),order(:)
    integer :: i,k
    call check_features(x)
    call require(self%loss=='log_loss','HistGradientBoostingClassifier requires log_loss')
    call require(self%class_weight=='none'.or.self%class_weight=='balanced','invalid histogram class_weight')
    call require(size(y)==size(x,1),'HistGradientBoosting target count mismatch')
    order=histogram_argsort(real(y,dp));allocate(classes(size(y)));k=0
    do i=1,size(y)
      if(i>1) then
        if(y(order(i))==y(order(i-1))) cycle
      end if
      k=k+1;classes(k)=y(order(i))
    end do
    classes=classes(:k)
    if(self%warm_start.and.allocated(self%predictors_)) then
      call require(size(classes)==size(self%classes_),'HistGradientBoosting warm-start classes changed')
      call require(all(classes==self%classes_),'HistGradientBoosting warm-start classes changed')
    end if
    self%classes_=classes;allocate(encoded(size(y)),cw(size(classes)));cw=1
    w=weights(size(y),sample_weight)
    if(self%class_weight=='balanced') then
      do k=1,size(classes)
        cw(k)=real(size(y),dp)/(size(classes)*real(count(y==classes(k)),dp))
      end do
    end if
    if(allocated(self%class_weights)) then
      call require(size(self%class_weights)==size(classes),'histogram class weight width mismatch')
      call require(all(ieee_is_finite(self%class_weights)),'histogram class weights must be finite')
      call require(all(self%class_weights>=0),'histogram class weights must be nonnegative')
      cw=self%class_weights
    end if
    do i=1,size(y)
      k=label_index(classes,y(i));encoded(i)=k-1;w(i)=ieee_product(w(i),cw(k))
    end do
    call require(all(ieee_is_finite(w)).and.ieee_is_finite(ieee_total(w)),'histogram class weight overflow')
    call require(sum(w)>0,'histogram class weights require positive total weight')
    if(present(sample_weight)) self%fitted_with_sample_weight_=.true.
    if(size(classes)<=2) then
      call fit_core(self,x,encoded,w,.true.,'binary',.5_dp,size(classes), &
        present(sample_weight).or.allocated(self%class_weights).or.self%class_weight=='balanced')
    else
      call fit_core(self,x,encoded,w,.true.,'multiclass',.5_dp,size(classes), &
        present(sample_weight).or.allocated(self%class_weights).or.self%class_weight=='balanced')
    end if
  end subroutine
  function boost_partial_dependence(self,grid,target_features) result(average)
    class(histogram_boosting), intent(in) :: self
    real(dp), intent(in) :: grid(:,:)
    integer, intent(in) :: target_features(:)
    real(dp), allocatable :: average(:,:)
    integer :: stage,k
    call require(allocated(self%predictors_),'HistGradientBoosting is not fitted')
    call require(.not.self%fitted_with_sample_weight_, &
      'HistGradientBoosting recursion does not support explicit fit sample weights')
    call require(size(grid,2)==size(target_features),'HistGradientBoosting partial dependence grid width mismatch')
    call require(all(target_features>=1).and.all(target_features<=self%n_features_in_), &
      'HistGradientBoosting partial dependence target indices must be in 1..n_features')
    allocate(average(self%n_trees_per_iteration_,size(grid,1)));average=0
    do stage=1,self%n_iter_
      do k=1,self%n_trees_per_iteration_
        call self%predictors_(stage,k)%compute_partial_dependence(grid,target_features,average(k,:))
      end do
    end do
  end function
  function boost_raw(self,x) result(raw)
    class(histogram_boosting), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: raw(:,:),encoded_x(:,:)
    integer :: stage,k
    call require(allocated(self%predictors_),'HistGradientBoosting is not fitted')
    call check_features(x,self%n_features_in_)
    encoded_x=encode_categories(self,x)
    raw=spread(self%baseline_prediction_,1,size(x,1))
    do stage=1,self%n_iter_
      do k=1,self%n_trees_per_iteration_
        raw(:,k)=raw(:,k)+self%predictors_(stage,k)%predict(encoded_x,self%known_cat_bits_)
      end do
    end do
  end function
  function boost_staged_raw(self,x) result(raw)
    class(histogram_boosting), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: raw(:,:,:),current(:,:),encoded_x(:,:)
    integer :: stage,k
    call require(allocated(self%predictors_),'HistGradientBoosting is not fitted')
    call check_features(x,self%n_features_in_)
    allocate(raw(size(x,1),self%n_trees_per_iteration_,self%n_iter_))
    encoded_x=encode_categories(self,x)
    current=spread(self%baseline_prediction_,1,size(x,1))
    do stage=1,self%n_iter_
      do k=1,self%n_trees_per_iteration_
        current(:,k)=current(:,k)+self%predictors_(stage,k)%predict(encoded_x,self%known_cat_bits_)
      end do
      raw(:,:,stage)=current
    end do
  end function
  function regressor_predict(self,x) result(prediction)
    class(hist_gradient_boosting_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prediction(:),raw(:,:)
    raw=self%raw_predict(x);prediction=raw(:,1)
    if(self%loss_=='poisson'.or.self%loss_=='gamma') then
      call require(all(prediction<log(huge(1._dp))),'HistGradientBoosting prediction overflow')
      prediction=exp(prediction)
    end if
  end function
  function regressor_staged(self,x) result(prediction)
    class(hist_gradient_boosting_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prediction(:,:),raw(:,:,:)
    raw=self%staged_raw_predict(x);prediction=raw(:,1,:)
    if(self%loss_=='poisson'.or.self%loss_=='gamma') then
      call require(all(prediction<log(huge(1._dp))),'HistGradientBoosting prediction overflow')
      prediction=exp(prediction)
    end if
  end function
  real(dp) function regressor_score(self,x,y,sample_weight) result(score)
    class(hist_gradient_boosting_regressor), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    score=r2_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  function probabilities(raw) result(proba)
    real(dp), intent(in) :: raw(:,:)
    real(dp), allocatable :: proba(:,:)
    integer :: i,k
    k=size(raw,2);allocate(proba(size(raw,1),max(2,k)))
    if(k==1) then
      proba(:,2)=sigmoid(raw(:,1));proba(:,1)=1-proba(:,2)
    else
      do i=1,size(raw,1)
        proba(i,:)=exp(raw(i,:)-maxval(raw(i,:)));proba(i,:)=proba(i,:)/sum(proba(i,:))
      end do
    end if
  end function
  function classifier_proba(self,x) result(proba)
    class(hist_gradient_boosting_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: proba(:,:)
    proba=probabilities(self%raw_predict(x))
  end function
  function classifier_predict(self,x) result(prediction)
    class(hist_gradient_boosting_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: prediction(:)
    real(dp), allocatable :: raw(:,:)
    integer :: i,k
    raw=self%raw_predict(x);allocate(prediction(size(x,1)))
    do i=1,size(prediction)
      k=maxloc(raw(i,:),dim=1)
      if(size(raw,2)==1) k=merge(2,1,raw(i,1)>0)
      prediction(i)=self%classes_(min(k,size(self%classes_)))
    end do
  end function
  function boost_decision(self,x) result(raw)
    class(hist_gradient_boosting_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: raw(:,:)
    raw=self%raw_predict(x)
  end function
  function classifier_staged_proba(self,x) result(proba)
    class(hist_gradient_boosting_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: proba(:,:,:),raw(:,:,:)
    integer :: stage
    raw=self%staged_raw_predict(x);allocate(proba(size(x,1),max(2,size(raw,2)),size(raw,3)))
    do stage=1,size(raw,3)
      proba(:,:,stage)=probabilities(raw(:,:,stage))
    end do
  end function
  function classifier_staged(self,x) result(prediction)
    class(hist_gradient_boosting_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: prediction(:,:)
    real(dp), allocatable :: raw(:,:,:)
    integer :: i,j,k
    raw=self%staged_raw_predict(x);allocate(prediction(size(x,1),self%n_iter_))
    do j=1,self%n_iter_
      do i=1,size(x,1)
        k=maxloc(raw(i,:,j),dim=1)
        if(size(raw,2)==1) k=merge(2,1,raw(i,1,j)>0)
        prediction(i,j)=self%classes_(min(k,size(self%classes_)))
      end do
    end do
  end function
  real(dp) function classifier_score(self,x,y,sample_weight) result(score)
    class(hist_gradient_boosting_classifier), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    score=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
end module
