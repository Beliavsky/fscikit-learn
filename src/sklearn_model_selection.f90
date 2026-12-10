module sklearn_model_selection
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_numpy_ordering,only:numpy_argsort
  use sklearn_group_stratification,only:stratified_group_kfold
  use sklearn_sgd_clone,only:clone_quantile_parameters,reset_sgd_fit
  use sklearn_weighted_linear, only: weighted_ridge_loo
  use sklearn_common
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use sklearn_sparse,only:csr_matrix
  use sklearn_sparse_ridge_cv,only:sparse_ridge_loo,dense_ridge_eigen_loo
  use sklearn_resampling
  use sklearn_linear_model
  use sklearn_metrics, only: r2_score
  use sklearn_named_metrics,only:is_regression_scorer,named_regression_score
  implicit none
  private
  public :: train_test_split,shuffle_indices,kfold,stratified_kfold,time_series_split,index_split
  public :: group_kfold,leave_one_out,leave_one_group_out,predefined_split
  public :: shuffle_split,stratified_shuffle_split,group_shuffle_split
  public :: repeated_kfold,repeated_stratified_kfold,leave_p_out,leave_p_groups_out
  public :: cross_val_score,ridge_cv
  public :: stratified_group_kfold
  type :: kfold
    integer :: n_splits=5,random_state=0
    logical :: shuffle=.false.
  contains
    procedure :: split=>kfold_split
    procedure :: get_n_splits=>kfold_count
  end type
  type :: stratified_kfold
    integer :: n_splits=5,random_state=0
    logical :: shuffle=.false.
  contains
    procedure :: split=>stratified_split
    procedure :: get_n_splits=>stratified_count
  end type
  type :: time_series_split
    integer :: n_splits=5,test_size=0,gap=0,max_train_size=0
  contains
    procedure :: split=>time_split
  end type
  ! Dense index splitters following sklearn/model_selection/_split.py (BSD-3-Clause).
  type :: group_kfold
    integer :: n_splits=5,random_state=0
    logical :: shuffle=.false.
  contains
    procedure :: split=>group_split
    procedure :: get_n_splits=>group_fold_count
  end type
  type :: leave_one_out
  contains
    procedure :: split=>loo_split
  end type
  type :: leave_one_group_out
  contains
    procedure :: split=>logo_split
  end type
  type :: predefined_split
  contains
    procedure :: split=>predefined_indices
  end type
  type, extends(ridge) :: ridge_cv
    real(dp), allocatable :: alphas(:),cv_scores_(:),cv_results_(:,:)
    real(dp),allocatable::cv_results_multi_(:,:,:)
    logical::select_alpha_per_target=.false.
    real(dp),allocatable::alphas_selected_(:),best_scores_(:),cv_scores_per_target_(:,:)
    logical :: store_cv_results=.false.
    character(64)::scoring='auto'
    character(8)::gcv_mode='auto'
    type(index_split),allocatable::splits(:)
    integer :: cv=0
    real(dp) :: alpha_=0,best_score_=0
  contains
    procedure :: fit_dense=>ridge_cv_fit
    procedure :: fit_dense_weighted=>ridge_cv_weighted,fit_scalar_dw=>ridge_cv_scalar_weight
    procedure::fit_matrix=>ridge_cv_matrix_fit,fit_scalar_dm=>ridge_cv_matrix_scalar_weight
    procedure::fit_sparse=>ridge_cv_sparse_fit,fit_scalar_sv=>ridge_cv_sparse_scalar
    procedure::fit_sparse_matrix=>ridge_cv_sparse_matrix,fit_scalar_sm=>ridge_cv_sparse_matrix_scalar
    procedure::fit_csc=>ridge_cv_csc_fit,fit_csc_scalar=>ridge_cv_csc_scalar
    procedure::fit_csc_matrix=>ridge_cv_csc_matrix,fit_csc_matrix_scalar=>ridge_cv_csc_matrix_scalar
    generic::fit=>fit_csc,fit_csc_scalar,fit_csc_matrix,fit_csc_matrix_scalar
    procedure::predict_csc=>ridge_cv_predict_csc,predict_matrix_csc=>ridge_cv_predict_matrix_csc
    generic::predict=>predict_csc
    generic::predict_matrix=>predict_matrix_csc
    procedure::score_csc=>ridge_cv_score_csc,score_matrix_csc=>ridge_cv_score_matrix_csc
    generic::score=>score_csc,score_matrix_csc
  end type
  interface cross_val_score
    module procedure cross_val_quantile,cross_val_quantile_scalar
    module procedure cross_val_regression,cross_val_logistic
    module procedure cross_val_regression_weights,cross_val_regression_scalar
  end interface
contains
  function shuffle_indices(n,random_state) result(order)
    integer, intent(in) :: n
    integer, intent(in), optional :: random_state
    integer :: order(n),i,j,tmp
    real(dp) :: r
    call require(n>0,'cannot shuffle empty indices')
    if(present(random_state)) call seed_rng(random_state)
    order=[(i,i=1,n)]
    do i=n,2,-1
      call random_number(r); j=1+int(r*i)
      tmp=order(i); order(i)=order(j); order(j)=tmp
    end do
  end function
  ! Source train_test_split returns sliced arrays; this binding returns indices.
  subroutine split_size_argument(value,fraction,number)
    class(*),intent(in)::value
    real(dp),intent(out)::fraction
    integer,intent(out)::number
    logical::is_fraction
    fraction=-1;number=0;is_fraction=.false.
    select type(value)
    type is(integer)
      call require(value>0,'integer split size must be positive');number=value
    type is(integer(int64))
      call require(value>0.and.value<=int(huge(number),int64),'split count exceeds native index range')
      number=int(value)
    type is(real(dp))
      fraction=value;is_fraction=.true.
    class default
      call require(.false.,'split size must be an integer or real(dp)')
    end select
    if(is_fraction)then
      call require(ieee_is_finite(fraction),'split size fraction must be finite')
      call require(fraction>0.and.fraction<1,'split size fraction must lie between zero and one')
    end if
  end subroutine
  subroutine train_test_split(n_samples,train,test,test_size,random_state,shuffle,stratify,train_size)
    integer, intent(in) :: n_samples
    integer, allocatable, intent(out) :: train(:),test(:)
    class(*), intent(in), optional :: test_size,train_size
    integer, intent(in), optional :: random_state,stratify(:)
    logical, intent(in), optional :: shuffle
    type(shuffle_split)::plain
    type(stratified_shuffle_split)::stratified
    type(index_split),allocatable::folds(:)
    integer::ntrain,ntest,i
    logical::shuf
    call require(n_samples>1,'train_test_split requires at least two samples')
    plain%n_splits=1
    if(present(random_state))then
      call require(random_state>=0,'train_test_split random_state must be nonnegative')
      plain%random_state=random_state
    end if
    if(present(test_size))call split_size_argument(test_size,plain%test_size,plain%test_count)
    if(present(train_size))call split_size_argument(train_size,plain%train_size,plain%train_count)
    if(.not.present(test_size).and..not.present(train_size))plain%test_size=.25_dp
    call split_sizes(plain,n_samples,ntrain,ntest)
    shuf=.true.;if(present(shuffle))shuf=shuffle
    if(.not.shuf)then
      call require(.not.present(stratify),'stratification requires shuffling')
      train=[(i,i=1,ntrain)];test=[(i,i=ntrain+1,ntrain+ntest)]
    else if(present(stratify))then
      call require(size(stratify)==n_samples,'stratify size mismatch')
      stratified%n_splits=1;stratified%random_state=plain%random_state
      stratified%train_count=ntrain;stratified%test_count=ntest
      folds=stratified%split(stratify);train=folds(1)%train;test=folds(1)%test
    else
      plain%train_size=-1;plain%test_size=-1
      plain%train_count=ntrain;plain%test_count=ntest
      folds=plain%split(n_samples);train=folds(1)%train;test=folds(1)%test
    end if
  end subroutine
  integer function kfold_count(self) result(n)
    class(kfold),intent(in)::self
    n=self%n_splits
  end function
  integer function stratified_count(self) result(n)
    class(stratified_kfold),intent(in)::self
    n=self%n_splits
  end function
  function kfold_split(self,n_samples) result(folds)
    class(kfold), intent(in) :: self
    integer, intent(in) :: n_samples
    type(index_split), allocatable :: folds(:)
    type(repeated_kfold)::seeded
    integer :: i,first,last,width,n
    integer, allocatable :: order(:)
    n=self%n_splits; call require(n>=2.and.n<=n_samples,'invalid KFold n_splits')
    if(self%shuffle)then
      seeded%n_splits=n;seeded%n_repeats=1;seeded%random_state=self%random_state
      folds=seeded%split(n_samples);return
    end if
    allocate(folds(n)); order=[(i,i=1,n_samples)]
    first=1
    do i=1,n
      width=n_samples/n+merge(1,0,i<=mod(n_samples,n)); last=first+width-1
      folds(i)%test=order(first:last); folds(i)%train=[order(:first-1),order(last+1:)]
      first=last+1
    end do
  end function
  function stratified_split(self,y,rare_class_warning) result(folds)
    class(stratified_kfold), intent(in) :: self
    integer, intent(in) :: y(:)
    logical,optional,intent(out)::rare_class_warning
    type(index_split), allocatable :: folds(:)
    type(repeated_stratified_kfold)::seeded
    integer, allocatable :: classes(:),members(:),assignment(:),counts(:),allocation(:,:)
    integer :: c,i,j,n,k,offset,position,temp
    n=self%n_splits; call require(n>=2.and.n<=size(y),'invalid stratified n_splits')
    classes=unique_labels(y); k=size(classes)
    ! Source encodes classes by first appearance, including unshuffled mode.
    do i=2,k
      temp=classes(i);j=i-1
      do while(j>=1)
        if(findloc(y,classes(j),dim=1)<findloc(y,temp,dim=1))exit
        classes(j+1)=classes(j);j=j-1
      end do
      classes(j+1)=temp
    end do
    counts=[(count(y==classes(c)),c=1,k)]
    call require(any(counts>=n),'stratified n_splits exceeds every class count')
    if(present(rare_class_warning))rare_class_warning=n>minval(counts)
    if(self%shuffle)then
      seeded%n_splits=n;seeded%n_repeats=1;seeded%random_state=self%random_state
      folds=seeded%split(y);return
    end if
    allocate(folds(n),assignment(size(y)),allocation(n,k)); allocation=0
    offset=0
    do c=1,k
      do i=1,count(y==classes(c))
        j=1+mod(offset+i-1,n); allocation(j,c)=allocation(j,c)+1
      end do
      offset=offset+count(y==classes(c))
    end do
    do c=1,k
      members=pack([(i,i=1,size(y))],y==classes(c))
      position=1
      do j=1,n
        assignment(members(position:position+allocation(j,c)-1))=j
        position=position+allocation(j,c)
      end do
    end do
    do i=1,n
      folds(i)%test=pack([(j,j=1,size(y))],assignment==i)
      folds(i)%train=pack([(j,j=1,size(y))],assignment/=i)
    end do
  end function
  function time_split(self,n_samples) result(folds)
    class(time_series_split), intent(in) :: self
    integer, intent(in) :: n_samples
    type(index_split), allocatable :: folds(:)
    integer :: n,width,start,finish,first,i,j
    n=self%n_splits; width=self%test_size
    call require(n>=2.and.self%gap>=0.and.self%max_train_size>=0,'invalid time series controls')
    if(width==0) width=n_samples/(n+1)
    call require(width>0.and.n_samples-n*width-self%gap>0,'not enough time series samples')
    allocate(folds(n))
    do i=1,n
      start=n_samples-(n-i+1)*width+1; finish=start-self%gap-1; first=1
      if(self%max_train_size>0) first=max(1,finish-self%max_train_size+1)
      folds(i)%train=[(j,j=first,finish)]; folds(i)%test=[(j,j=start,start+width-1)]
    end do
  end function
  integer function group_fold_count(self) result(n)
    class(group_kfold),intent(in)::self
    n=self%n_splits
  end function
  function group_split(self,groups) result(folds)
    class(group_kfold), intent(in) :: self
    integer, intent(in) :: groups(:)
    type(index_split), allocatable :: folds(:)
    integer, allocatable :: labels(:),counts(:),order(:),loads(:),assignment(:),ids(:)
    type(legacy_random_state)::rng
    integer :: i,j,k,c,n,width,first,last,fold,temp
    call require(size(groups)>0,'GroupKFold groups must be nonempty')
    labels=unique_labels(groups); n=self%n_splits; k=size(labels)
    call require(n>=2.and.n<=k,'GroupKFold requires 2 <= n_splits <= number of groups')
    allocate(counts(k),order(k),loads(n),assignment(size(groups)))
    if(self%shuffle)then
      order=[(i,i=1,k)];call rng%seed(self%random_state)
      do i=k,2,-1
        j=rng%integer_index(i);temp=order(i);order(i)=order(j);order(j)=temp
      end do
      first=1
      do fold=1,n
        width=k/n
        if(fold<=mod(k,n))width=width+1
        last=first+width-1
        do i=first,last
          where(groups==labels(order(i)))assignment=fold
        end do
        first=last+1
      end do
    else
      do i=1,k
        counts(i)=count(groups==labels(i))
      end do
      ! Native counts fit int32 and hence convert exactly to real64. The
      ! installed NumPy int64/float64 kernels share the same tie ordering.
      order=numpy_argsort(real(counts,dp));order=order(k:1:-1)
      loads=0
      do i=1,k
        c=order(i); j=minloc(loads,dim=1)
        where(groups==labels(c)) assignment=j
        loads(j)=loads(j)+counts(c)
      end do
    end if
    allocate(folds(n)); ids=[(i,i=1,size(groups))]
    do i=1,n
      folds(i)%test=pack(ids,assignment==i); folds(i)%train=pack(ids,assignment/=i)
    end do
  end function
  function loo_split(self,n_samples) result(folds)
    class(leave_one_out), intent(in) :: self
    integer, intent(in) :: n_samples
    type(index_split), allocatable :: folds(:)
    integer :: i,j
    call require(n_samples>=2,'LeaveOneOut requires at least two samples')
    allocate(folds(n_samples))
    do i=1,n_samples
      folds(i)%test=[i]; folds(i)%train=[(j,j=1,i-1),(j,j=i+1,n_samples)]
    end do
  end function
  function logo_split(self,groups) result(folds)
    class(leave_one_group_out), intent(in) :: self
    integer, intent(in) :: groups(:)
    type(index_split), allocatable :: folds(:)
    integer, allocatable :: labels(:),ids(:)
    integer :: i
    call require(size(groups)>0,'LeaveOneGroupOut groups must be nonempty')
    labels=unique_labels(groups)
    call require(size(labels)>=2,'LeaveOneGroupOut requires at least two groups')
    allocate(folds(size(labels))); ids=[(i,i=1,size(groups))]
    do i=1,size(labels)
      folds(i)%test=pack(ids,groups==labels(i)); folds(i)%train=pack(ids,groups/=labels(i))
    end do
  end function
  function predefined_indices(self,test_fold) result(folds)
    class(predefined_split), intent(in) :: self
    integer, intent(in) :: test_fold(:)
    type(index_split), allocatable :: folds(:)
    integer, allocatable :: labels(:),ids(:)
    integer :: i
    ! -1 is the only special label. Other integers, including negatives, are folds.
    if(size(test_fold)==0) then
      allocate(folds(0)); return
    end if
    labels=unique_labels(test_fold); labels=pack(labels,labels/=-1)
    allocate(folds(size(labels))); ids=[(i,i=1,size(test_fold))]
    do i=1,size(labels)
      folds(i)%test=pack(ids,test_fold==labels(i)); folds(i)%train=pack(ids,test_fold/=labels(i))
    end do
  end function
  function cross_val_regression(estimator,x,y,cv) result(scores)
    class(linear_regression),intent(in)::estimator
    real(dp),intent(in)::x(:,:),y(:)
    integer,optional,intent(in)::cv
    real(dp),allocatable::scores(:)
    scores=regression_cv_folds(estimator,x,y,cv)
  end function
  function cross_val_regression_weights(estimator,x,y,cv,sample_weight)result(scores)
    class(linear_regression),intent(in)::estimator
    real(dp),intent(in)::x(:,:),y(:),sample_weight(:)
    integer,optional,intent(in)::cv
    real(dp),allocatable::scores(:)
    scores=regression_cv_folds(estimator,x,y,cv,sample_weight)
  end function
  function cross_val_regression_scalar(estimator,x,y,cv,sample_weight)result(scores)
    class(linear_regression),intent(in)::estimator
    real(dp),intent(in)::x(:,:),y(:),sample_weight
    integer,optional,intent(in)::cv
    real(dp),allocatable::scores(:)
    scores=regression_cv_folds(estimator,x,y,cv,spread(sample_weight,1,size(y)))
  end function
  function regression_cv_folds(estimator,x,y,cv,sample_weight)result(scores)
    class(linear_regression), intent(in) :: estimator
    real(dp), intent(in) :: x(:,:),y(:)
    integer, intent(in), optional :: cv
    real(dp),intent(in),optional::sample_weight(:)
    real(dp), allocatable :: scores(:)
    class(linear_regression), allocatable :: model
    type(kfold) :: splitter
    type(index_split), allocatable :: folds(:)
    integer :: i
    call check_xy(x,size(y)); if(present(cv)) splitter%n_splits=cv
    if(present(sample_weight))call require(size(sample_weight)==size(y),'CV sample_weight length mismatch')
    folds=splitter%split(size(y)); allocate(scores(size(folds)))
    do i=1,size(folds)
      allocate(model,source=estimator);call reset_sgd_fit(model)
      if(present(sample_weight))then
        call model%fit(x(folds(i)%train,:),y(folds(i)%train),sample_weight(folds(i)%train))
      else
        call model%fit(x(folds(i)%train,:),y(folds(i)%train))
      end if
      scores(i)=model%score(x(folds(i)%test,:),y(folds(i)%test))
      deallocate(model)
    end do
  end function
  function cross_val_quantile(estimator,x,y,cv,sample_weight)result(scores)
    type(quantile_regressor),intent(in)::estimator
    real(dp),intent(in)::x(:,:),y(:)
    integer,optional,intent(in)::cv
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp),allocatable::scores(:)
    type(quantile_regressor)::model
    type(kfold)::splitter
    type(index_split),allocatable::folds(:)
    integer::i
    call check_xy(x,size(y));if(present(cv))splitter%n_splits=cv
    if(present(sample_weight))call require(size(sample_weight)==size(y),'CV sample_weight length mismatch')
    folds=splitter%split(size(y));allocate(scores(size(folds)))
    do i=1,size(folds)
      model=clone_quantile_parameters(estimator)
      if(present(sample_weight))then
        call model%fit(x(folds(i)%train,:),y(folds(i)%train),sample_weight(folds(i)%train))
      else
        call model%fit(x(folds(i)%train,:),y(folds(i)%train))
      end if
      scores(i)=model%score(x(folds(i)%test,:),y(folds(i)%test))
    end do
  end function
  function cross_val_quantile_scalar(estimator,x,y,cv,sample_weight)result(scores)
    type(quantile_regressor),intent(in)::estimator
    real(dp),intent(in)::x(:,:),y(:),sample_weight
    integer,optional,intent(in)::cv
    real(dp),allocatable::scores(:)
    scores=cross_val_quantile(estimator,x,y,cv,spread(sample_weight,1,size(y)))
  end function
  function cross_val_logistic(estimator,x,y,cv) result(scores)
    class(logistic_regression), intent(in) :: estimator
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    integer, intent(in), optional :: cv
    real(dp), allocatable :: scores(:)
    class(logistic_regression), allocatable :: model
    type(stratified_kfold) :: splitter
    type(index_split), allocatable :: folds(:)
    integer :: i
    call check_xy(x,size(y)); if(present(cv)) splitter%n_splits=cv
    folds=splitter%split(y); allocate(scores(size(folds)))
    do i=1,size(folds)
      allocate(model,source=estimator)
      call model%fit(x(folds(i)%train,:),y(folds(i)%train))
      scores(i)=model%score(x(folds(i)%test,:),y(folds(i)%test))
      deallocate(model)
    end do
  end function
  subroutine ridge_cv_fit(self,x,y)
    class(ridge_cv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    call ridge_cv_train(self,x,y)
  end subroutine
  subroutine ridge_cv_weighted(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight(:)
    call ridge_cv_train(self,x,y,sample_weight)
  end subroutine
  subroutine ridge_cv_scalar_weight(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:),sample_weight
    real(dp)::weights(size(y))
    call require(self%cv/=0.or.allocated(self%splits).or.self%scoring=='auto', &
      'explicit RidgeCV LOO scoring requires array sample weights, as in sklearn 1.6.1')
    weights=sample_weight
    call ridge_cv_train(self,x,y,weights)
  end subroutine
  subroutine ridge_cv_train(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:)
    real(dp),intent(in),optional::sample_weight(:)
    type(ridge) :: model
    type(linear_regression)::loo_model
    type(kfold) :: splitter
    type(index_split), allocatable :: folds(:)
    real(dp) :: score
    real(dp),allocatable::prediction(:)
    logical::valid_score,fit_possible
    integer :: i,j,best
    call require(.not.self%positive,'RidgeCV does not support positive coefficients')
    call require(self%gcv_mode=='auto'.or.self%gcv_mode=='svd'.or.self%gcv_mode=='eigen','invalid RidgeCV gcv_mode')
    call require(.not.(self%select_alpha_per_target.and.self%scoring/='auto'), &
      'sklearn 1.6.1 per-target scoring requires a matrix target')
    call require(.not.(self%select_alpha_per_target.and.(self%cv/=0.or.allocated(self%splits))), &
      'cv!=None and alpha_per_target=True are incompatible')
    if(allocated(self%alphas_selected_))deallocate(self%alphas_selected_)
    if(allocated(self%best_scores_))deallocate(self%best_scores_)
    if(allocated(self%cv_scores_per_target_))deallocate(self%cv_scores_per_target_)
    call require(self%scoring=='auto'.or.is_regression_scorer(self%scoring),'unknown RidgeCV regression scorer')
    call require(.not.(self%store_cv_results.and.(self%cv/=0.or.allocated(self%splits))), &
      'cv!=None and store_cv_results=True are incompatible')
    call check_xy(x,size(y))
    call check_x(reshape(y,[size(y),1]))
    if(present(sample_weight))then
      call require(size(sample_weight)==size(y),'RidgeCV sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'RidgeCV sample weights must be finite')
      call require(all(sample_weight>=0),'RidgeCV sample weights must be nonnegative')
    endif
    if(.not.allocated(self%alphas)) self%alphas=[0.1_dp,1._dp,10._dp]
    model%fit_intercept=self%fit_intercept
    if(self%cv==0.and..not.allocated(self%splits)) then
      loo_model%fit_intercept=self%fit_intercept
      if(self%gcv_mode=='eigen'.or.(self%gcv_mode=='auto'.and.size(x,1)<=size(x,2)))then
        if(self%store_cv_results)then
          if(allocated(self%cv_results_multi_))deallocate(self%cv_results_multi_)
          call dense_ridge_eigen_loo(loo_model,x,y,self%alphas,self%alpha_,self%best_score_,self%cv_scores_, &
            sample_weight,self%cv_results_,self%scoring)
        else
          call dense_ridge_eigen_loo(loo_model,x,y,self%alphas,self%alpha_,self%best_score_,self%cv_scores_, &
            sample_weight,scoring=self%scoring)
        endif
      else
      if(self%store_cv_results)then
        if(allocated(self%cv_results_multi_))deallocate(self%cv_results_multi_)
        call weighted_ridge_loo(loo_model,x,y,self%alphas,self%alpha_,self%best_score_,self%cv_scores_, &
          sample_weight,self%cv_results_,self%scoring)
      else
        call weighted_ridge_loo(loo_model,x,y,self%alphas,self%alpha_,self%best_score_,self%cv_scores_, &
          sample_weight,scoring=self%scoring)
      endif
      endif
      model%coef_=loo_model%coef_;model%intercept_=loo_model%intercept_;model%rank_=loo_model%rank_
      model%coef_matrix_=reshape(model%coef_,[1,size(x,2)]);model%intercepts_=[model%intercept_]
      model%n_features_in_=size(x,2);model%n_targets_=1;model%matrix_target_=.false.
      model%solver_='svd';model%converged_=.true.
      if(self%gcv_mode=='eigen'.or.(self%gcv_mode=='auto'.and.size(x,1)<=size(x,2)))model%solver_='eigen'
      self%ridge=model
      if(self%select_alpha_per_target)then
        self%alphas_selected_=[self%alpha_];self%best_scores_=[self%best_score_]
        self%cv_scores_per_target_=reshape(self%cv_scores_,[1,size(self%alphas)])
      endif
      self%alpha=self%alpha_; return
    end if
    if(allocated(self%splits))then
      call require(size(self%splits)>0,'RidgeCV needs at least one explicit split')
      folds=self%splits
      do j=1,size(folds)
        call require(allocated(folds(j)%train).and.allocated(folds(j)%test),'RidgeCV split indices must be allocated')
        call require(all(folds(j)%train>=1).and.all(folds(j)%train<=size(y)),'RidgeCV train index out of bounds')
        call require(all(folds(j)%test>=1).and.all(folds(j)%test<=size(y)),'RidgeCV test index out of bounds')
      enddo
    else
      call require(self%cv>=2,'RidgeCV cv must be zero (LOO) or at least two')
      splitter%n_splits=self%cv;folds=splitter%split(size(y))
    endif
    call require(all(ieee_is_finite(self%alphas)),'RidgeCV alphas must be finite')
    call require(size(self%alphas)>0.and.all(self%alphas>=0),'invalid ridge CV alphas')
    fit_possible=.false.
    do j=1,size(folds)
      if(size(folds(j)%train)==0)cycle
      if(present(sample_weight))then
        if(model%fit_intercept.and.all(sample_weight(folds(j)%train)==0))cycle
      endif
      fit_possible=.true.
    enddo
    call require(fit_possible,'all RidgeCV training folds failed')
    self%cv_scores_=self%alphas*0
    do i=1,size(self%alphas)
      model%alpha=self%alphas(i); score=0
      do j=1,size(folds)
        if(size(folds(j)%train)==0.or.size(folds(j)%test)==0)then
          score=ieee_value(0._dp,ieee_quiet_nan)
          cycle
        endif
        if(present(sample_weight))then
          ! GridSearchCV records a failed zero-mass centered training fold as
          ! NaN, then still refits the selected candidate on the full data.
          if(model%fit_intercept.and.all(sample_weight(folds(j)%train)==0))then
            score=ieee_value(0._dp,ieee_quiet_nan)
            cycle
          endif
          call model%fit(x(folds(j)%train,:),y(folds(j)%train),sample_weight(folds(j)%train))
        else
          call model%fit(x(folds(j)%train,:),y(folds(j)%train))
        endif
        if(self%scoring=='auto')then
          score=score+r2_score(y(folds(j)%test),model%predict(x(folds(j)%test,:)))
        else
          prediction=model%predict(x(folds(j)%test,:));valid_score=.true.
          ! Source GridSearchCV records a metric-domain exception as NaN.
          select case(trim(self%scoring))
          case('neg_mean_squared_log_error','neg_root_mean_squared_log_error')
            valid_score=all(y(folds(j)%test)>-1).and.all(prediction>-1)
          case('neg_mean_poisson_deviance')
            valid_score=all(y(folds(j)%test)>=0).and.all(prediction>0)
          case('neg_mean_gamma_deviance')
            valid_score=all(y(folds(j)%test)>0).and.all(prediction>0)
          end select
          if(valid_score)then
            score=score+named_regression_score(self%scoring,y(folds(j)%test),prediction)
          else
            score=ieee_value(0._dp,ieee_quiet_nan)
          endif
        endif
      end do
      self%cv_scores_(i)=score/size(folds)
    end do
    best=1
    do i=2,size(self%alphas)
      if(ieee_is_nan(self%cv_scores_(i)))cycle
      if(ieee_is_nan(self%cv_scores_(best)))then
        best=i
      else if(self%cv_scores_(i)>self%cv_scores_(best))then
        best=i
      endif
    enddo
    self%alpha_=self%alphas(best)
    self%best_score_=self%cv_scores_(best); self%alpha=self%alpha_
    model%alpha=self%alpha_
    if(present(sample_weight))then
      call model%fit(x,y,sample_weight)
    else
      call model%fit(x,y)
    endif
    self%ridge=model
  end subroutine
  subroutine ridge_cv_matrix_scalar_weight(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:),sample_weight
    real(dp)::weights(size(x,1))
    call require(self%cv/=0.or.allocated(self%splits).or.self%scoring=='auto', &
      'explicit RidgeCV LOO scoring requires array sample weights, as in sklearn 1.6.1')
    weights=sample_weight
    call ridge_cv_matrix_fit(self,x,y,weights)
  end subroutine
  subroutine ridge_cv_matrix_fit(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(ridge_cv)::column
    type(ridge)::model
    real(dp),allocatable::scores(:,:),stored(:,:,:)
    logical::loo,unsupported_matrix_metric
    integer::k,j,best
    call require(.not.self%positive,'RidgeCV does not support positive coefficients')
    call require(self%gcv_mode=='auto'.or.self%gcv_mode=='svd'.or.self%gcv_mode=='eigen','invalid RidgeCV gcv_mode')
    call require(.not.(self%select_alpha_per_target.and.(self%cv/=0.or.allocated(self%splits))), &
      'cv!=None and alpha_per_target=True are incompatible')
    if(allocated(self%alphas_selected_))deallocate(self%alphas_selected_)
    if(allocated(self%best_scores_))deallocate(self%best_scores_)
    if(allocated(self%cv_scores_per_target_))deallocate(self%cv_scores_per_target_)
    call check_x(x);call check_x(y)
    call require(size(x,1)==size(y,1),'RidgeCV target sample count mismatch')
    loo=self%cv==0.and..not.allocated(self%splits)
    unsupported_matrix_metric=.not.self%select_alpha_per_target.and.size(y,2)>1.and.(self%scoring=='neg_max_error'.or. &
      self%scoring=='neg_mean_gamma_deviance'.or.self%scoring=='neg_mean_poisson_deviance')
    call require(.not.(loo.and.unsupported_matrix_metric),'RidgeCV scorer does not support multiple outputs')
    column%cv=self%cv;column%fit_intercept=self%fit_intercept;column%scoring=self%scoring;column%gcv_mode=self%gcv_mode
    column%store_cv_results=self%store_cv_results
    if(allocated(self%alphas))column%alphas=self%alphas
    if(allocated(self%splits))column%splits=self%splits
    if(self%select_alpha_per_target)allocate(self%alphas_selected_(size(y,2)),self%best_scores_(size(y,2)))
    do k=1,size(y,2)
      if(present(sample_weight))then
        call column%fit(x,y(:,k),sample_weight)
      else
        call column%fit(x,y(:,k))
      endif
      if(k==1)then
        self%alphas=column%alphas
        allocate(scores(size(self%alphas),size(y,2)))
        if(self%store_cv_results)allocate(stored(size(y,1),size(y,2),size(self%alphas)))
      endif
      scores(:,k)=column%cv_scores_
      if(self%select_alpha_per_target)then
        self%alphas_selected_(k)=column%alpha_;self%best_scores_(k)=column%best_score_
      endif
      if(self%store_cv_results)stored(:,k,:)=column%cv_results_
    enddo
    self%cv_scores_=sum(scores,dim=2)/size(y,2)
    if(unsupported_matrix_metric)self%cv_scores_=ieee_value(0._dp,ieee_quiet_nan)
    best=1
    do j=2,size(self%alphas)
      if(ieee_is_nan(self%cv_scores_(j)))cycle
      if(ieee_is_nan(self%cv_scores_(best)))then
        best=j
      else if(self%cv_scores_(j)>self%cv_scores_(best))then
        best=j
      endif
    enddo
    self%alpha_=self%alphas(best);self%best_score_=self%cv_scores_(best)
    if(self%select_alpha_per_target)then
      self%cv_scores_per_target_=transpose(scores)
      self%alpha_=self%alphas_selected_(1);self%best_score_=self%best_scores_(1)
    endif
    model%alpha=self%alpha_;model%fit_intercept=self%fit_intercept
    if(self%select_alpha_per_target)model%alpha_per_target=self%alphas_selected_
    call model%fit(x,y,sample_weight)
    self%ridge=model
    if(loo.and.size(y,2)==1)then
      self%matrix_target_=.false.;self%coef_=self%coef_matrix_(1,:);self%intercept_=self%intercepts_(1)
    endif
    if(self%store_cv_results)then
      self%cv_results_multi_=stored
      if(allocated(self%cv_results_))deallocate(self%cv_results_)
    endif
  end subroutine
  subroutine ridge_cv_sparse_fit(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),intent(in),optional::sample_weight(:)
    type(ridge) :: model
    type(linear_regression)::loo_model
    type(kfold) :: splitter
    type(index_split), allocatable :: folds(:)
    real(dp) :: score
    real(dp),allocatable::prediction(:)
    logical::valid_score,fit_possible
    integer :: i,j,best
    call require(.not.self%positive,'RidgeCV does not support positive coefficients')
    call require(self%gcv_mode=='auto'.or.self%gcv_mode=='svd'.or.self%gcv_mode=='eigen','invalid RidgeCV gcv_mode')
    call require(.not.(self%select_alpha_per_target.and.self%scoring/='auto'), &
      'sklearn 1.6.1 per-target scoring requires a matrix target')
    call require(.not.(self%select_alpha_per_target.and.(self%cv/=0.or.allocated(self%splits))), &
      'cv!=None and alpha_per_target=True are incompatible')
    if(allocated(self%alphas_selected_))deallocate(self%alphas_selected_)
    if(allocated(self%best_scores_))deallocate(self%best_scores_)
    if(allocated(self%cv_scores_per_target_))deallocate(self%cv_scores_per_target_)
    call require(self%scoring=='auto'.or.is_regression_scorer(self%scoring),'unknown RidgeCV regression scorer')
    call require(.not.(self%store_cv_results.and.(self%cv/=0.or.allocated(self%splits))), &
      'cv!=None and store_cv_results=True are incompatible')
    call x%validate()
    call require(x%n_rows==size(y).and.x%n_cols>0.and.x%n_rows>0,"RidgeCV sparse dimensions mismatch")
    call require(all(ieee_is_finite(x%data)),"RidgeCV sparse data must be finite")
    call check_x(reshape(y,[size(y),1]))
    if(present(sample_weight))then
      call require(size(sample_weight)==size(y),'RidgeCV sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'RidgeCV sample weights must be finite')
      call require(all(sample_weight>=0),'RidgeCV sample weights must be nonnegative')
    endif
    if(.not.allocated(self%alphas)) self%alphas=[0.1_dp,1._dp,10._dp]
    model%fit_intercept=self%fit_intercept
    if(self%cv==0.and..not.allocated(self%splits)) then
      loo_model%fit_intercept=self%fit_intercept
      if(self%store_cv_results)then
        if(allocated(self%cv_results_multi_))deallocate(self%cv_results_multi_)
        call sparse_ridge_loo(loo_model,x,y,self%alphas,self%alpha_,self%best_score_,self%cv_scores_, &
          sample_weight,self%cv_results_,self%scoring,self%gcv_mode)
      else
        call sparse_ridge_loo(loo_model,x,y,self%alphas,self%alpha_,self%best_score_,self%cv_scores_, &
          sample_weight,scoring=self%scoring,gcv_mode=self%gcv_mode)
      endif
      model%coef_=loo_model%coef_;model%intercept_=loo_model%intercept_;model%rank_=loo_model%rank_
      model%coef_matrix_=reshape(model%coef_,[1,x%n_cols]);model%intercepts_=[model%intercept_]
      model%n_features_in_=x%n_cols;model%n_targets_=1;model%matrix_target_=.false.
      model%solver_='eigen';model%converged_=.true.
      self%ridge=model
      if(self%select_alpha_per_target)then
        self%alphas_selected_=[self%alpha_];self%best_scores_=[self%best_score_]
        self%cv_scores_per_target_=reshape(self%cv_scores_,[1,size(self%alphas)])
      endif
      self%alpha=self%alpha_; return
    end if
    if(allocated(self%splits))then
      call require(size(self%splits)>0,'RidgeCV needs at least one explicit split')
      folds=self%splits
      do j=1,size(folds)
        call require(allocated(folds(j)%train).and.allocated(folds(j)%test),'RidgeCV split indices must be allocated')
        call require(all(folds(j)%train>=1).and.all(folds(j)%train<=size(y)),'RidgeCV train index out of bounds')
        call require(all(folds(j)%test>=1).and.all(folds(j)%test<=size(y)),'RidgeCV test index out of bounds')
      enddo
    else
      call require(self%cv>=2,'RidgeCV cv must be zero (LOO) or at least two')
      splitter%n_splits=self%cv;folds=splitter%split(size(y))
    endif
    call require(all(ieee_is_finite(self%alphas)),'RidgeCV alphas must be finite')
    call require(size(self%alphas)>0.and.all(self%alphas>=0),'invalid ridge CV alphas')
    fit_possible=.false.
    do j=1,size(folds)
      if(size(folds(j)%train)==0)cycle
      if(present(sample_weight))then
        if(model%fit_intercept.and.all(sample_weight(folds(j)%train)==0))cycle
      endif
      fit_possible=.true.
    enddo
    call require(fit_possible,'all RidgeCV training folds failed')
    self%cv_scores_=self%alphas*0
    do i=1,size(self%alphas)
      model%alpha=self%alphas(i); score=0
      do j=1,size(folds)
        if(size(folds(j)%train)==0.or.size(folds(j)%test)==0)then
          score=ieee_value(0._dp,ieee_quiet_nan)
          cycle
        endif
        if(present(sample_weight))then
          ! GridSearchCV records a failed zero-mass centered training fold as
          ! NaN, then still refits the selected candidate on the full data.
          if(model%fit_intercept.and.all(sample_weight(folds(j)%train)==0))then
            score=ieee_value(0._dp,ieee_quiet_nan)
            cycle
          endif
          call model%fit(ridge_cv_rows(x,folds(j)%train),y(folds(j)%train),sample_weight(folds(j)%train))
        else
          call model%fit(ridge_cv_rows(x,folds(j)%train),y(folds(j)%train))
        endif
        if(self%scoring=='auto')then
          score=score+r2_score(y(folds(j)%test),model%predict(ridge_cv_rows(x,folds(j)%test)))
        else
          prediction=model%predict(ridge_cv_rows(x,folds(j)%test));valid_score=.true.
          ! Source GridSearchCV records a metric-domain exception as NaN.
          select case(trim(self%scoring))
          case('neg_mean_squared_log_error','neg_root_mean_squared_log_error')
            valid_score=all(y(folds(j)%test)>-1).and.all(prediction>-1)
          case('neg_mean_poisson_deviance')
            valid_score=all(y(folds(j)%test)>=0).and.all(prediction>0)
          case('neg_mean_gamma_deviance')
            valid_score=all(y(folds(j)%test)>0).and.all(prediction>0)
          end select
          if(valid_score)then
            score=score+named_regression_score(self%scoring,y(folds(j)%test),prediction)
          else
            score=ieee_value(0._dp,ieee_quiet_nan)
          endif
        endif
      end do
      self%cv_scores_(i)=score/size(folds)
    end do
    best=1
    do i=2,size(self%alphas)
      if(ieee_is_nan(self%cv_scores_(i)))cycle
      if(ieee_is_nan(self%cv_scores_(best)))then
        best=i
      else if(self%cv_scores_(i)>self%cv_scores_(best))then
        best=i
      endif
    enddo
    self%alpha_=self%alphas(best)
    self%best_score_=self%cv_scores_(best); self%alpha=self%alpha_
    model%alpha=self%alpha_
    if(present(sample_weight))then
      call model%fit(x,y,sample_weight)
    else
      call model%fit(x,y)
    endif
    self%ridge=model
  end subroutine
  subroutine ridge_cv_sparse_matrix(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(ridge_cv)::column
    type(ridge)::model
    type(linear_regression)::loo_model
    real(dp)::selected,selected_score
    real(dp),allocatable::single_scores(:)
    real(dp),allocatable::scores(:,:),stored(:,:,:)
    logical::loo,unsupported_matrix_metric
    integer::k,j,best
    call require(.not.self%positive,'RidgeCV does not support positive coefficients')
    call require(self%gcv_mode=='auto'.or.self%gcv_mode=='svd'.or.self%gcv_mode=='eigen','invalid RidgeCV gcv_mode')
    call require(.not.(self%select_alpha_per_target.and.(self%cv/=0.or.allocated(self%splits))), &
      'cv!=None and alpha_per_target=True are incompatible')
    if(allocated(self%alphas_selected_))deallocate(self%alphas_selected_)
    if(allocated(self%best_scores_))deallocate(self%best_scores_)
    if(allocated(self%cv_scores_per_target_))deallocate(self%cv_scores_per_target_)
    call x%validate();call check_x(y)
    call require(x%n_rows>0.and.x%n_cols>0.and.all(ieee_is_finite(x%data)),"invalid RidgeCV sparse design")
    call require(x%n_rows==size(y,1),'RidgeCV target sample count mismatch')
    loo=self%cv==0.and..not.allocated(self%splits)
    unsupported_matrix_metric=.not.self%select_alpha_per_target.and.size(y,2)>1.and.(self%scoring=='neg_max_error'.or. &
      self%scoring=='neg_mean_gamma_deviance'.or.self%scoring=='neg_mean_poisson_deviance')
    call require(.not.(loo.and.unsupported_matrix_metric),'RidgeCV scorer does not support multiple outputs')
    column%cv=self%cv;column%fit_intercept=self%fit_intercept;column%scoring=self%scoring;column%gcv_mode=self%gcv_mode
    column%store_cv_results=self%store_cv_results
    if(allocated(self%alphas))column%alphas=self%alphas
    if(allocated(self%splits))column%splits=self%splits
    if(self%select_alpha_per_target)allocate(self%alphas_selected_(size(y,2)),self%best_scores_(size(y,2)))
    do k=1,size(y,2)
      if(present(sample_weight))then
        call column%fit(x,y(:,k),sample_weight)
      else
        call column%fit(x,y(:,k))
      endif
      if(k==1)then
        self%alphas=column%alphas
        allocate(scores(size(self%alphas),size(y,2)))
        if(self%store_cv_results)allocate(stored(size(y,1),size(y,2),size(self%alphas)))
      endif
      scores(:,k)=column%cv_scores_
      if(self%select_alpha_per_target)then
        self%alphas_selected_(k)=column%alpha_;self%best_scores_(k)=column%best_score_
      endif
      if(self%store_cv_results)stored(:,k,:)=column%cv_results_
    enddo
    self%cv_scores_=sum(scores,dim=2)/size(y,2)
    if(unsupported_matrix_metric)self%cv_scores_=ieee_value(0._dp,ieee_quiet_nan)
    best=1
    do j=2,size(self%alphas)
      if(ieee_is_nan(self%cv_scores_(j)))cycle
      if(ieee_is_nan(self%cv_scores_(best)))then
        best=j
      else if(self%cv_scores_(j)>self%cv_scores_(best))then
        best=j
      endif
    enddo
    self%alpha_=self%alphas(best);self%best_score_=self%cv_scores_(best)
    if(self%select_alpha_per_target)then
      self%cv_scores_per_target_=transpose(scores)
      self%alpha_=self%alphas_selected_(1);self%best_score_=self%best_scores_(1)
    endif
    model%alpha=self%alpha_;model%fit_intercept=self%fit_intercept
    if(self%select_alpha_per_target)model%alpha_per_target=self%alphas_selected_
    if(loo)then
      allocate(model%coef_matrix_(size(y,2),x%n_cols),model%intercepts_(size(y,2)))
      loo_model%fit_intercept=self%fit_intercept
      do k=1,size(y,2)
        selected=self%alpha_
        if(self%select_alpha_per_target)selected=self%alphas_selected_(k)
        call sparse_ridge_loo(loo_model,x,y(:,k),[selected],model%alpha,selected_score,single_scores,sample_weight,gcv_mode=self%gcv_mode)
        model%coef_matrix_(k,:)=loo_model%coef_;model%intercepts_(k)=loo_model%intercept_
      enddo
      model%n_features_in_=x%n_cols;model%n_targets_=size(y,2);model%matrix_target_=.true.
      model%solver_='eigen';model%converged_=.true.
      model%alpha=self%alpha_
    else
      call model%fit(x,y,sample_weight)
    endif
    self%ridge=model
    if(loo.and.size(y,2)==1)then
      self%matrix_target_=.false.;self%coef_=self%coef_matrix_(1,:);self%intercept_=self%intercepts_(1)
    endif
    if(self%store_cv_results)then
      self%cv_results_multi_=stored
      if(allocated(self%cv_results_))deallocate(self%cv_results_)
    endif
  end subroutine
  subroutine ridge_cv_sparse_scalar(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    call require(self%cv/=0.or.allocated(self%splits).or.self%scoring=='auto', &
      'explicit RidgeCV LOO scoring requires array sample weights, as in sklearn 1.6.1')
    call ridge_cv_sparse_fit(self,x,y,spread(sample_weight,1,x%n_rows))
  end subroutine
  subroutine ridge_cv_sparse_matrix_scalar(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    call require(self%cv/=0.or.allocated(self%splits).or.self%scoring=='auto', &
      'explicit RidgeCV LOO scoring requires array sample weights, as in sklearn 1.6.1')
    call ridge_cv_sparse_matrix(self,x,y,spread(sample_weight,1,x%n_rows))
  end subroutine
  function ridge_cv_rows(x,rows)result(z)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::rows(:)
    type(csr_matrix)::z
    integer::i,a,b,offset
    z%n_rows=size(rows);z%n_cols=x%n_cols;allocate(z%indptr(size(rows)+1));z%indptr(1)=1
    do i=1,size(rows)
      z%indptr(i+1)=z%indptr(i)+x%indptr(rows(i)+1)-x%indptr(rows(i))
    enddo
    allocate(z%indices(z%indptr(size(rows)+1)-1),z%data(z%indptr(size(rows)+1)-1))
    do i=1,size(rows)
      a=x%indptr(rows(i));b=x%indptr(rows(i)+1)-1;offset=z%indptr(i)
      z%indices(offset:offset+b-a)=x%indices(a:b);z%data(offset:offset+b-a)=x%data(a:b)
    enddo
  end function
  ! CSC conversion copies only the active compressed prefix. Caller-owned
  ! values, pointers, duplicate entries and unused capacity stay unchanged.
  subroutine ridge_cv_csc_fit(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call self%fit(csr_from_csc(x),y,sample_weight)
  end subroutine
  subroutine ridge_cv_csc_scalar(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:),sample_weight
    call self%fit(csr_from_csc(x),y,sample_weight)
  end subroutine
  subroutine ridge_cv_csc_matrix(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call self%fit(csr_from_csc(x),y,sample_weight)
  end subroutine
  subroutine ridge_cv_csc_matrix_scalar(self,x,y,sample_weight)
    class(ridge_cv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:),sample_weight
    call self%fit(csr_from_csc(x),y,sample_weight)
  end subroutine
  function ridge_cv_predict_csc(self,x)result(y)
    class(ridge_cv),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp)::y(x%n_rows)
    y=self%predict(csr_from_csc(x))
  end function
  function ridge_cv_predict_matrix_csc(self,x)result(y)
    class(ridge_cv),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::y(:,:)
    y=self%predict_matrix(csr_from_csc(x))
  end function
  real(dp)function ridge_cv_score_csc(self,x,y,sample_weight)result(value)
    class(ridge_cv),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=self%score(csr_from_csc(x),y,sample_weight)
  end function
  real(dp)function ridge_cv_score_matrix_csc(self,x,y,sample_weight)result(value)
    class(ridge_cv),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    value=self%score(csr_from_csc(x),y,sample_weight)
  end function
end module
