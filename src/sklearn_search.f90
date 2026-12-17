! Dense grid/randomized/successive-halving search contracts: sklearn 1.6.1
! model_selection/_search.py, _validation.py and _split.py (BSD-3-Clause).
! Native typed interfaces are original MIT contributions.
module sklearn_search
  use sklearn_metrics,only:roc_auc_score,average_precision_score
  use sklearn_isolation_bridge,only:outlier_supported
  use sklearn_compose,only:transformed_target_regressor
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_iterative_impute,only:iterative_imputer
  use, intrinsic :: iso_fortran_env, only: int64
  use sklearn_common, only: dp,require,unique_labels,argsort
  use sklearn_resampling, only: resample
  use sklearn_numpy_ordering, only: numpy_argsort
  use sklearn_feature_composition,only:mutable_transform_model,unsupervised_score_supported,mixed_transform_model,model_score_samples
  use sklearn_kmeans_search,only:kmeans_supported,transform_kmeans_model
  use sklearn_mixture_protocol,only:component_predictor_supported,component_probability_supported
  use sklearn_frozen,only:frozen_estimator
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_pipeline,only:pipeline,inverse_model,inverse_supported
  use sklearn_sequential_selection,only:sequential_feature_selector
  use sklearn_recursive_selection,only:rfe
  use sklearn_parameter_space
  use sklearn_search_adapters
  use sklearn_search_adapters,only:check_xy=>check_meta_xy
  use sklearn_model_selection, only: index_split,kfold
  use sklearn_matrix_models,only:matrix_model_classifier,matrix_model_fit,matrix_model_set_params, &
    matrix_model_pairwise,matrix_integer_labels,matrix_model_score,matrix_model_predict,matrix_model_response, &
    matrix_model_check_scoring,matrix_search_prediction=>matrix_prediction
  use sklearn_matrix_scorers,only:native_matrix_score
  use sklearn_metric_scorers,only:metric_scorer,metric_response,make_scorer
  use sklearn_named_metrics,only:is_clustering_scorer,named_clustering_score,known_scorer,is_regression_scorer,named_regression_score,named_label_score
  use sklearn_matrix_responses,only:matrix_response_score,is_matrix_response_scorer
  use sklearn_mlp_adapters,only:reset_mlp_fit
  use sklearn_ieee_math, only: ieee_mean,ieee_difference,ieee_product
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  private
  public :: grid_search_cv,randomized_search_cv,search_cv_results,search_scorer
  public :: halving_grid_search_cv,halving_random_search_cv
  public :: parameter_grid,parameter_axis,parameter_value,parameter_item,parameter_set,param,affinity_param
  public :: enumerate_grids,sample_parameters
  public :: matrix_search_prediction
  type :: search_cv_results
    integer, allocatable :: iter(:),n_resources(:)
    type(parameter_set), allocatable :: params(:)
    character(64), allocatable :: metric_names(:)
    real(dp), allocatable :: split_test_score(:,:,:),mean_test_score(:,:),std_test_score(:,:)
    real(dp), allocatable :: split_train_score(:,:,:),mean_train_score(:,:),std_train_score(:,:)
    integer, allocatable :: rank_test_score(:,:)
    real(dp), allocatable :: fit_time(:,:),score_time(:,:),mean_fit_time(:),std_fit_time(:), &
      mean_score_time(:),std_score_time(:)
  end type
  abstract interface
    subroutine search_matrix_fit_function(model,x,y,sample_weight)
      import dp
      class(*),intent(inout)::model
      real(dp),intent(in)::x(:,:),y(:,:)
      real(dp),optional,intent(in)::sample_weight(:)
    end subroutine
    real(dp) function search_matrix_score_function(model,x,y,name,scoring) result(value)
      import dp
      class(*),intent(in)::model
      real(dp),intent(in)::x(:,:),y(:,:)
      character(*),intent(in)::name,scoring
    end function
    function search_matrix_response_function(model,x,method) result(value)
      import dp,matrix_search_prediction
      class(*),intent(in)::model
      real(dp),intent(in)::x(:,:)
      character(*),intent(in)::method
      type(matrix_search_prediction)::value
    end function
    real(dp) function search_score_function(model,x,yr,yi) result(value)
      import dp
      class(*), intent(in) :: model
      real(dp), intent(in) :: x(:,:)
      real(dp), optional, intent(in) :: yr(:)
      integer, optional, intent(in) :: yi(:)
    end function
    subroutine search_fit_function(model,x,yr,yi,sample_weight)
      import dp
      class(*), intent(inout) :: model
      real(dp), intent(in) :: x(:,:)
      real(dp), optional, intent(in) :: yr(:),sample_weight(:)
      integer, optional, intent(in) :: yi(:)
    end subroutine
    subroutine search_parameter_function(model,parameters)
      import parameter_set
      class(*), intent(inout) :: model
      type(parameter_set), intent(in) :: parameters
    end subroutine
    integer function search_refit_function(results) result(index)
      import search_cv_results
      type(search_cv_results), intent(in) :: results
    end function
  end interface
  type::scoring_response_cache
    type(metric_response)::response(3)
    logical::ready(3)=.false.
  end type
  type :: search_scorer
    character(64) :: name='score',scoring='auto'
    procedure(search_score_function), pointer, nopass :: func=>null()
    type(metric_scorer)::metric
  end type
  type :: grid_search_cv
    class(*), allocatable :: estimator,best_estimator_
    class(*),allocatable::matrix_base_estimator
    logical::matrix_pairwise=.false.
    procedure(search_matrix_fit_function),pointer,nopass::matrix_fit_func=>null()
    procedure(search_matrix_score_function),pointer,nopass::matrix_scorer_func=>null()
    procedure(search_matrix_response_function),pointer,nopass::matrix_response_func=>null()
    type(parameter_grid), allocatable :: param_grid(:)
    type(index_split), allocatable :: cv_splits(:),folds_(:)
    type(search_scorer), allocatable :: scorers(:),scorers_(:)
    character(64) :: scoring='auto',refit_metric=''
    type(metric_scorer)::metric
    character(16) :: task='auto',error_score='raise'
    integer :: cv=5,n_splits_=0,n_features_in_=0,best_index_=0,refit_metric_=0
    logical :: refit=.true.,return_train_score=.false.,multimetric_=.false.,best_score_available_=.false.
    real(dp) :: best_score_=0,refit_time_=0
    type(parameter_set) :: best_params_
    type(search_cv_results) :: cv_results_
    integer, allocatable :: classes_(:)
    procedure(search_score_function), pointer, nopass :: scorer_func=>null()
    procedure(search_parameter_function), pointer, nopass :: set_params_func=>null()
    procedure(search_fit_function), pointer, nopass :: fit_func=>null()
    procedure(search_refit_function), pointer, nopass :: refit_func=>null()
    logical, private :: fitted_=.false.,classifier_=.false.,matrix_target_=.false.
  contains
    procedure,private::score_real_mutable,score_integer_mutable,score_real_matrix_mutable,score_integer_matrix_mutable,score_logical_matrix_mutable
    generic::score_mutable=>score_real_mutable,score_integer_mutable,score_real_matrix_mutable,score_integer_matrix_mutable,score_logical_matrix_mutable
    procedure::predict_mutable
    procedure::predict_class_mutable
    procedure::predict_proba_mutable
    procedure::decision_function_mutable
    procedure::predict_matrix_mutable
    procedure::predict_class_matrix_mutable
    procedure::matrix_response_mutable
    procedure :: fit_real,fit_integer,fit_real_matrix,fit_integer_matrix,fit_logical_matrix
    generic :: fit=>fit_real,fit_integer,fit_real_matrix,fit_integer_matrix,fit_logical_matrix
    procedure::transform,transform_mixed,inverse_transform,score_samples
    procedure::transform_mutable=>search_transform_mutable
    procedure::transform_mixed_mutable=>search_transform_mixed_mutable
    procedure :: predict_matrix,predict_class_matrix,matrix_response
    procedure :: predict,predict_class,predict_proba,decision_function
    procedure :: score_real,score_integer,score_real_matrix,score_integer_matrix,score_logical_matrix
    generic :: score=>score_real,score_integer,score_real_matrix,score_integer_matrix,score_logical_matrix
  end type
  type, extends(grid_search_cv) :: randomized_search_cv
    integer :: n_iter=10,random_state=0
  end type
  ! sklearn 1.6.1 model_selection/_search_successive_halving.py (BSD-3-Clause).
  ! Zero resource/count controls select Source auto/exhaust; positive values
  ! select explicit counts. min_resources_mode='auto' chooses each class default.
  type, extends(grid_search_cv) :: halving_grid_search_cv
    real(dp) :: factor=3
    character(64) :: resource='n_samples'
    character(8) :: min_resources_mode='auto'
    integer :: min_resources=0,max_resources=0,random_state=0
    logical :: aggressive_elimination=.false.
    integer :: min_resources_=0,max_resources_=0,n_iterations_=0
    integer :: n_required_iterations_=0,n_possible_iterations_=0,n_remaining_candidates_=0
    integer, allocatable :: n_resources_(:),n_candidates_(:)
  contains
    procedure :: fit_real=>halving_fit_real,fit_integer=>halving_fit_integer
    procedure :: fit_real_matrix=>halving_fit_real_matrix,fit_integer_matrix=>halving_fit_integer_matrix
    procedure :: fit_logical_matrix=>halving_fit_logical_matrix
  end type
  type, extends(halving_grid_search_cv) :: halving_random_search_cv
    integer :: n_candidates=0
  end type
contains
  subroutine halving_fit_real(self,x,y,sample_weight)
    class(halving_grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    integer,allocatable::labels(:)
    if(.not.present(y))then
      call check_meta_x(x)
      call require(allocated(self%estimator),'search estimator is unallocated')
      call halving_fit_core(self,x,sample_weight=sample_weight);return
    end if
    call check_xy(x,size(y));call require(all(ieee_is_finite(y)),'halving targets must be finite')
    if(classifier_task(self))then
      labels=integral_labels(y);call halving_fit_core(self,x,yi=labels,sample_weight=sample_weight)
    else
      call halving_fit_core(self,x,yr=y,sample_weight=sample_weight)
    end if
  end subroutine
  subroutine halving_fit_integer(self,x,y,sample_weight)
    class(halving_grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    call check_xy(x,size(y))
    if(classifier_task(self))then
      call halving_fit_core(self,x,yi=y,sample_weight=sample_weight)
    else
      call halving_fit_core(self,x,yr=real(y,dp),sample_weight=sample_weight)
    end if
  end subroutine
  subroutine halving_fit_real_matrix(self,x,y,sample_weight)
    class(halving_grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call check_xy(x,size(y,1));call require(size(y,2)>0,'halving matrix targets must have outputs')
    call require(all(ieee_is_finite(y)),'halving matrix targets must be finite')
    call halving_fit_core(self,x,ym=y,sample_weight=sample_weight)
  end subroutine
  subroutine halving_fit_integer_matrix(self,x,y,sample_weight)
    class(halving_grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call self%fit_real_matrix(x,real(y,dp),sample_weight)
  end subroutine
  subroutine halving_fit_logical_matrix(self,x,y,sample_weight)
    class(halving_grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    logical,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call self%fit_real_matrix(x,merge(1._dp,0._dp,y),sample_weight)
  end subroutine
  subroutine halving_fit_core(self,x,yr,yi,ym,sample_weight)
    class(halving_grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::yr(:),ym(:,:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    type(grid_search_cv)::initial,stage
    type(search_cv_results)::results
    type(parameter_set),allocatable::candidates(:)
    type(index_split),allocatable::folds(:),sampled(:)
    type(kfold)::splitter
    class(*),allocatable::model
    integer,allocatable::labels(:),matrix_labels(:,:),order(:),ids(:)
    real(dp),allocatable::scores(:)
    character(8)::mode
    integer::n,nf,nc,total,it,power,nr,keep,i,j,k,offset,best,first,last,nan_count,draws
    integer(int64)::start
    real(dp)::fraction,budget
    logical::classifier,randomized,pairwise
    self%fitted_=.false.
    call require(allocated(self%estimator),'halving estimator is unallocated')
    call require(allocated(self%param_grid),'halving param_grid is unallocated')
    call require(.not.allocated(self%scorers),'halving supports a single scorer')
    call require(.not.associated(self%refit_func),'halving refit must be boolean')
    call require(ieee_is_finite(self%factor),'halving factor must be finite')
    call require(self%factor>1,'halving factor must exceed one')
    call require(self%min_resources>=0.and.self%max_resources>=0,'halving resource counts must be nonnegative')
    call require(len_trim(self%resource)>0,'halving resource name must be nonempty')
    randomized=.false.;select type(self)
    class is(halving_random_search_cv);randomized=.true.
    end select
    mode=self%min_resources_mode
    if(mode=='auto')then
      mode='exhaust';if(randomized)mode='smallest'
    end if
    call require(mode=='smallest'.or.mode=='exhaust','halving min_resources_mode must be auto, smallest or exhaust')
    initial=self%grid_search_cv;n=size(x,1)
    if(present(ym))then
      classifier=matrix_classifier_task(self)
      if(classifier)matrix_labels=matrix_integer_labels(ym)
    else
      classifier=present(yi)
    end if
    if(allocated(self%cv_splits))then
      folds=self%cv_splits
    else if(present(yi))then
      folds=stratified_folds(yi,self%cv)
    else if(present(ym).and.classifier)then
      if(size(ym,2)==1)then
        folds=stratified_folds(matrix_labels(:,1),self%cv)
      else
        splitter%n_splits=self%cv;folds=splitter%split(n)
      end if
    else
      splitter%n_splits=self%cv;folds=splitter%split(n)
    end if
    call validate_folds(folds,n);nf=size(folds)
    self%max_resources_=self%max_resources
    if(self%max_resources==0)then
      call require(self%resource=='n_samples','halving max_resources=auto requires n_samples')
      self%max_resources_=n
    end if
    self%min_resources_=self%min_resources
    if(self%min_resources==0)then
      self%min_resources_=1
      if(self%resource=='n_samples')then
        self%min_resources_=2*nf
        if(classifier)then
          if(present(yi))labels=unique_labels(yi)
          if(present(ym))labels=unique_labels(reshape(matrix_labels,[size(matrix_labels)]))
          self%min_resources_=self%min_resources_*size(labels)
        end if
      end if
    end if
    call require(self%min_resources_>0.and.self%min_resources_<=self%max_resources_, &
      'halving minimum resources exceed maximum resources')
    select type(self)
    class is(halving_random_search_cv)
      call require(self%n_candidates>=0,'halving n_candidates must be nonnegative')
      call require(.not.(self%n_candidates==0.and.self%min_resources==0.and.mode=='exhaust'), &
        'halving candidates and minimum resources cannot both exhaust')
      draws=self%n_candidates
      if(draws==0)draws=self%max_resources_/self%min_resources_
      candidates=sample_parameters(self%param_grid,draws,self%random_state)
    class default
      candidates=enumerate_grids(self%param_grid)
    end select
    nc=size(candidates);call require(nc>0,'halving requires candidates')
    if(self%resource/='n_samples')then
      do i=1,nc
        call require(candidates(i)%find(trim(self%resource))==0,'halving resource occurs in searched parameters')
      end do
    end if
    self%n_required_iterations_=1+floor(log(real(nc,dp))/log(self%factor))
    if(self%min_resources==0.and.mode=='exhaust')then
      budget=self%factor**(self%n_required_iterations_-1)
      self%min_resources_=max(self%min_resources_,int(floor(real(self%max_resources_,dp)/budget)))
    end if
    self%n_possible_iterations_=1+floor(log(real(self%max_resources_/self%min_resources_,dp))/log(self%factor))
    self%n_iterations_=min(self%n_required_iterations_,self%n_possible_iterations_)
    if(self%aggressive_elimination)self%n_iterations_=self%n_required_iterations_
    if(allocated(self%n_resources_))deallocate(self%n_resources_)
    if(allocated(self%n_candidates_))deallocate(self%n_candidates_)
    allocate(self%n_resources_(self%n_iterations_),self%n_candidates_(self%n_iterations_))
    total=0
    do it=1,self%n_iterations_
      power=it-1
      if(self%aggressive_elimination)power=max(0,it-1-self%n_required_iterations_+self%n_possible_iterations_)
      budget=min(real(self%max_resources_,dp),self%factor**power*self%min_resources_)
      self%n_resources_(it)=int(budget);self%n_candidates_(it)=nc
      call require(total<=huge(total)-nc,'halving result count exceeds integer storage')
      total=total+nc;nc=ceiling(real(nc,dp)/self%factor)
    end do
    allocate(results%params(total),results%iter(total),results%n_resources(total), &
      results%split_test_score(total,nf,1),results%fit_time(total,nf),results%score_time(total,nf))
    if(self%return_train_score)allocate(results%split_train_score(total,nf,1))
    offset=0
    do it=1,self%n_iterations_
      stage=initial;stage%refit=.false.;nc=size(candidates);nr=self%n_resources_(it)
      if(allocated(stage%param_grid))deallocate(stage%param_grid)
      allocate(stage%param_grid(nc))
      do i=1,nc
        j=0;if(allocated(candidates(i)%items))j=size(candidates(i)%items)
        if(self%resource/='n_samples')then
          if(allocated(candidates(i)%items))then
            candidates(i)%items=[candidates(i)%items,parameter_item(trim(self%resource),param(nr))]
          else
            candidates(i)%items=[parameter_item(trim(self%resource),param(nr))]
          end if
          j=j+1
        end if
        allocate(stage%param_grid(i)%axes(j))
        do k=1,j
          stage%param_grid(i)%axes(k)%name=candidates(i)%items(k)%name
          stage%param_grid(i)%axes(k)%values=[candidates(i)%items(k)%value]
        end do
      end do
      sampled=folds
      if(self%resource=='n_samples')then
        fraction=real(nr,dp)/real(n,dp)
        do j=1,nf
          ids=resample(folds(j)%train,n_samples=int(fraction*size(folds(j)%train)), &
            replace=.false.,random_state=self%random_state);sampled(j)%train=ids
          ids=resample(folds(j)%test,n_samples=int(fraction*size(folds(j)%test)), &
            replace=.false.,random_state=self%random_state);sampled(j)%test=ids
        end do
      end if
      stage%cv_splits=sampled
      if(present(ym))then
        call stage%fit(x,ym,sample_weight)
      else if(present(yi))then
        call stage%fit(x,yi,sample_weight)
      else
        call stage%fit(x,yr,sample_weight)
      end if
      first=offset+1;last=offset+nc
      results%params(first:last)=candidates;results%iter(first:last)=it-1;results%n_resources(first:last)=nr
      results%split_test_score(first:last,:,:)=stage%cv_results_%split_test_score
      results%fit_time(first:last,:)=stage%cv_results_%fit_time;results%score_time(first:last,:)=stage%cv_results_%score_time
      if(self%return_train_score)results%split_train_score(first:last,:,:)=stage%cv_results_%split_train_score
      results%metric_names=stage%cv_results_%metric_names
      scores=stage%cv_results_%mean_test_score(:,1);order=numpy_argsort(scores)
      nan_count=count(ieee_is_nan(scores));order=cshift(order,-nan_count)
      keep=ceiling(real(nc,dp)/self%factor)
      ! Source keeps the tail of ascending argsort, including its tie ordering.
      if(it<self%n_iterations_)then
        candidates=candidates(order(nc-keep+1:))
        if(self%resource/='n_samples')then
          do i=1,keep
            j=candidates(i)%find(trim(self%resource))
            candidates(i)%items=pack(candidates(i)%items,[(k/=j,k=1,size(candidates(i)%items))])
          end do
        end if
      end if
      offset=last
    end do
    self%n_remaining_candidates_=keep
    call format_results(results,self%return_train_score)
    best=first
    do i=first,last
      if(ieee_is_nan(results%mean_test_score(i,1)))cycle
      if(ieee_is_nan(results%mean_test_score(best,1)))then
        best=i
      else if(results%mean_test_score(i,1)>results%mean_test_score(best,1))then
        best=i
      end if
    end do
    self%grid_search_cv=stage;self%param_grid=initial%param_grid
    if(allocated(self%cv_splits))deallocate(self%cv_splits)
    if(allocated(initial%cv_splits))self%cv_splits=initial%cv_splits
    self%folds_=folds;self%refit=initial%refit;self%cv_results_=results
    self%best_index_=best;self%best_params_=results%params(best)
    self%best_score_available_=.true.;self%best_score_=results%mean_test_score(best,1)
    if(self%refit)then
      call system_clock(start)
      if(present(ym))then
        ids=[(i,i=1,n)]
        call train_matrix_candidate(self,model,self%best_params_,x,ym,ids,ids,sample_weight,pairwise)
      else
        call train_candidate(self,model,self%best_params_,x,yr,yi,sample_weight)
        if(present(yi))self%classes_=unique_labels(yi)
      end if
      call move_alloc(model,self%best_estimator_);self%refit_time_=elapsed_clock(start)
    end if
    self%fitted_=.true.
  end subroutine
  function integral_labels(y) result(labels)
    real(dp), intent(in) :: y(:)
    integer, allocatable :: labels(:)
    call require(all(ieee_is_finite(y)),'search classifier targets must be finite')
    call require(all(y>=-real(huge(1),dp)-1).and.all(y<=real(huge(1),dp)), &
      'search classifier label exceeds integer range')
    call require(all(modulo(y,1._dp)==0),'search classifier targets must be integral')
    labels=int(y)
  end function
  logical function classifier_task(self) result(classifier)
    class(grid_search_cv), intent(in) :: self
    call require(allocated(self%estimator),'search estimator is unallocated')
    select case(self%task)
    case('classification');classifier=.true.
    case('regression');classifier=.false.
    case('auto');classifier=search_classifier(self%estimator)
    case default;call require(.false.,'search task must be auto, classification or regression')
    end select
  end function
  subroutine fit_real(self,x,y,sample_weight)
    class(grid_search_cv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    integer, allocatable :: labels(:)
    if(.not.present(y))then
      call check_meta_x(x)
      call require(allocated(self%estimator),'search estimator is unallocated')
      call fit_core(self,x,sample_weight=sample_weight);return
    end if
    call check_xy(x,size(y));call require(all(ieee_is_finite(y)),'search targets must be finite')
    if(classifier_task(self)) then
      labels=integral_labels(y);call fit_core(self,x,yi=labels,sample_weight=sample_weight)
    else
      call fit_core(self,x,yr=y,sample_weight=sample_weight)
    end if
  end subroutine
  subroutine fit_integer(self,x,y,sample_weight)
    class(grid_search_cv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    call check_xy(x,size(y))
    if(classifier_task(self)) then
      call fit_core(self,x,yi=y,sample_weight=sample_weight)
    else
      call fit_core(self,x,yr=real(y,dp),sample_weight=sample_weight)
    end if
  end subroutine
  function stratified_folds(y,n) result(folds)
    integer, intent(in) :: y(:),n
    type(index_split), allocatable :: folds(:)
    integer, allocatable :: classes(:),members(:),first(:),order(:),counts(:),assignment(:)
    integer :: c,j,i,offset,width,start,c_block
    call require(n>=2.and.n<=size(y),'search invalid stratified cv')
    classes=unique_labels(y);allocate(first(size(classes)),counts(size(classes)),assignment(size(y)))
    do c=1,size(classes)
      first(c)=findloc(y,classes(c),dim=1);counts(c)=count(y==classes(c))
    end do
    call require(.not.all(counts<n),'search cv exceeds every class count')
    order=argsort(real(first,dp));offset=0
    do i=1,size(classes)
      c=order(i);members=pack([(j,j=1,size(y))],y==classes(c));start=1
      do j=1,n
        width=0
        width=count(modulo([(offset+c_block-1,c_block=1,size(members))],n)==j-1)
        assignment(members(start:start+width-1))=j;start=start+width
      end do
      offset=offset+size(members)
    end do
    allocate(folds(n))
    do i=1,n
      folds(i)%train=pack([(j,j=1,size(y))],assignment/=i)
      folds(i)%test=pack([(j,j=1,size(y))],assignment==i)
    end do
  end function
  subroutine validate_folds(folds,n)
    type(index_split), intent(in) :: folds(:)
    integer, intent(in) :: n
    integer :: i
    call require(size(folds)>0,'search requires at least one CV split')
    do i=1,size(folds)
      call require(allocated(folds(i)%train).and.allocated(folds(i)%test),'search CV indices are unallocated')
      call require(size(folds(i)%train)>0.and.size(folds(i)%test)>0,'search CV splits must be nonempty')
      call require(all(folds(i)%train>=1).and.all(folds(i)%train<=n),'search train index out of bounds')
      call require(all(folds(i)%test>=1).and.all(folds(i)%test<=n),'search test index out of bounds')
    end do
  end subroutine
  subroutine configure_scorers(self)
    class(grid_search_cv), intent(inout) :: self
    integer :: i,j
    if(allocated(self%scorers_)) deallocate(self%scorers_)
    self%multimetric_=allocated(self%scorers)
    if(self%multimetric_) then
      call require(.not.self%metric%configured(),'search choose one metric or a scorer list')
      call require(.not.associated(self%scorer_func),'search choose scorer_func or scorers')
      call require(size(self%scorers)>0,'search scorers must be nonempty');self%scorers_=self%scorers
    else
      allocate(self%scorers_(1));self%scorers_(1)%scoring=self%scoring
      self%scorers_(1)%func=>self%scorer_func
      self%scorers_(1)%metric=self%metric
    end if
    self%refit_metric_=0
    do i=1,size(self%scorers_)
      if(self%scorers_(i)%metric%configured())then
        call require(.not.associated(self%scorers_(i)%func),'search choose metric scorer or estimator callback')
        call require(.not.associated(self%matrix_scorer_func),'search choose metric scorer or matrix callback')
      end if
      call require(len_trim(self%scorers_(i)%name)>0,'search scorer name must be nonempty')
      do j=1,i-1
        call require(self%scorers_(i)%name/=self%scorers_(j)%name,'search scorer names must be unique')
      end do
      if(self%scorers_(i)%name==self%refit_metric) self%refit_metric_=i
    end do
    if(.not.self%multimetric_) self%refit_metric_=1
    if(self%refit.and..not.associated(self%refit_func)) &
      call require(self%refit_metric_>0,'search multimetric refit requires a valid refit_metric')
  end subroutine
  real(dp) function evaluate(scorer,model,x,yr,yi) result(value)
    type(search_scorer), intent(in) :: scorer
    class(*), intent(in) :: model
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: yr(:)
    integer, optional, intent(in) :: yi(:)
    if(scorer%metric%configured())then
      call require(present(yr).or.present(yi),'metric scorer requires targets; use an estimator scorer callback')
      if(present(yr))then
        value=scorer%metric%score(model,x,yr)
      else
        value=scorer%metric%score(model,x,yi)
      end if
    else if(associated(scorer%func)) then
      value=scorer%func(model,x,yr,yi)
    else
      value=native_search_score(model,x,scorer%scoring,yr,yi)
    end if
  end function
  subroutine train_candidate(self,model,parameters,x,yr,yi,weights,train)
    class(grid_search_cv), intent(in) :: self
    class(*), allocatable, intent(out) :: model
    type(parameter_set), intent(in) :: parameters
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: yr(:),weights(:)
    integer, optional, intent(in) :: yi(:),train(:)
    real(dp),allocatable::features(:,:)
    allocate(model,source=self%estimator)
    call reset_search_clone(model)
    if(associated(self%set_params_func)) then
      call self%set_params_func(model,parameters)
    else
      call set_search_params(model,parameters)
    end if
    if(present(train))then
      features=slice_search_x(model,x,train,train)
      if(associated(self%fit_func))then
        call self%fit_func(model,features,yr,yi,weights)
      else
        call fit_search_native(model,features,yr,yi,weights)
      end if
    else
      if(associated(self%fit_func))then
        call self%fit_func(model,x,yr,yi,weights)
      else
        call fit_search_native(model,x,yr,yi,weights)
      end if
    end if
  end subroutine
  real(dp) function elapsed_clock(start) result(value)
    integer(int64), intent(in) :: start
    integer(int64) :: now,rate
    call system_clock(now,rate);value=max(0._dp,real(now-start,dp)/real(rate,dp))
  end function
  subroutine fit_core(self,x,yr,yi,sample_weight)
    class(grid_search_cv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: yr(:),sample_weight(:)
    integer, optional, intent(in) :: yi(:)
    type(scoring_response_cache)::response_cache
    type(kfold) :: splitter
    type(parameter_set), allocatable :: candidates(:)
    type(search_cv_results) :: empty
    class(*), allocatable :: model
    real(dp), allocatable :: train_y(:),test_y(:),weights(:),test_score(:),train_score(:)
    integer, allocatable :: train_labels(:),test_labels(:)
    integer :: i,j,k,nc,nf,nm,best
    integer(int64) :: start
    call require(self%error_score=='raise','native search supports only error_score=raise')
    call require(.not.associated(self%refit_func).or.self%refit,'search refit callback requires refit=true')
    call require(allocated(self%param_grid),'search param_grid is unallocated')
    call require(.not.associated(self%matrix_fit_func).and..not.associated(self%matrix_scorer_func), &
      'vector search targets cannot use matrix callbacks')
    call require(.not.associated(self%matrix_response_func),'vector search targets cannot use matrix response callbacks')
    self%matrix_target_=.false.
    self%fitted_=.false.;self%classifier_=present(yi);self%best_index_=0;self%refit_time_=0
    self%best_score_=ieee_value(0._dp,ieee_quiet_nan);self%best_score_available_=.false.
    self%best_params_=parameter_set();self%cv_results_=empty
    if(allocated(self%best_estimator_)) deallocate(self%best_estimator_)
    if(allocated(self%classes_)) deallocate(self%classes_)
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(x,1),'search fit weight count mismatch')
      call require(all(ieee_is_finite(sample_weight)),'search fit weights must be finite')
    end if
    select type(self)
    class is(randomized_search_cv)
      candidates=sample_parameters(self%param_grid,self%n_iter,self%random_state)
    class default
      candidates=enumerate_grids(self%param_grid)
    end select
    call require(size(candidates)>0,'search requires at least one candidate')
    if(allocated(self%cv_splits)) then
      self%folds_=self%cv_splits
    else if(present(yi)) then
      self%folds_=stratified_folds(yi,self%cv)
    else
      splitter%n_splits=self%cv;self%folds_=splitter%split(size(x,1))
    end if
    call validate_folds(self%folds_,size(x,1));call configure_scorers(self)
    if(.not.present(yr).and..not.present(yi))then
      do k=1,size(self%scorers_)
        if(associated(self%scorers_(k)%func))cycle
        call require(.not.self%scorers_(k)%metric%configured(),'target-free search requires an estimator scorer callback')
        call require(self%scorers_(k)%scoring=='auto','named supervised scorer requires targets')
        call require(unsupervised_score_supported(self%estimator).or.kmeans_supported(self%estimator),'estimator has no default target-free score')
      end do
    end if
    if(.not.associated(self%set_params_func))then
      select type(prototype=>self%estimator)
      type is(frozen_estimator)
        call require(.false.,'sklearn 1.6.1 direct FrozenEstimator search has a set_params return bug; wrap it in Pipeline')
      end select
    end if
    nc=size(candidates);nf=size(self%folds_);nm=size(self%scorers_)
    self%n_splits_=nf;self%n_features_in_=size(x,2);self%cv_results_%params=candidates
    allocate(self%cv_results_%metric_names(nm));self%cv_results_%metric_names=self%scorers_%name
    allocate(self%cv_results_%split_test_score(nc,nf,nm),self%cv_results_%fit_time(nc,nf), &
      self%cv_results_%score_time(nc,nf))
    if(self%return_train_score) allocate(self%cv_results_%split_train_score(nc,nf,nm))
    do i=1,nc
      do j=1,nf
        associate(fold=>self%folds_(j))
          if(present(yr)) then
            train_y=yr(fold%train);test_y=yr(fold%test)
          end if
          if(present(yi)) then
            train_labels=yi(fold%train);test_labels=yi(fold%test)
          end if
          if(present(sample_weight)) weights=sample_weight(fold%train)
          call system_clock(start)
          call train_candidate(self,model,candidates(i),x,train_y,train_labels,weights,train=fold%train)
          self%cv_results_%fit_time(i,j)=elapsed_clock(start)
          call system_clock(start)
          response_cache=scoring_response_cache()
          do k=1,nm
            self%cv_results_%split_test_score(i,j,k)=evaluate_mutable(self%scorers_(k),model,response_cache,slice_search_x(model,x,fold%test,fold%train),test_y,test_labels)
          end do
          self%cv_results_%score_time(i,j)=elapsed_clock(start)
          if(self%return_train_score) then
            response_cache=scoring_response_cache()
            do k=1,nm
              self%cv_results_%split_train_score(i,j,k)=evaluate_mutable(self%scorers_(k),model,response_cache,slice_search_x(model,x,fold%train,fold%train), &
                train_y,train_labels)
            end do
          end if
        end associate
      end do
    end do
    call format_results(self%cv_results_,self%return_train_score)
    if(associated(self%refit_func)) then
      best=self%refit_func(self%cv_results_)
      call require(best>=1.and.best<=nc,'search refit callback index out of bounds')
    else if(self%refit_metric_>0.and.(self%refit.or..not.self%multimetric_)) then
      best=minloc(self%cv_results_%rank_test_score(:,self%refit_metric_),dim=1)
      self%best_score_available_=.true.;self%best_score_=self%cv_results_%mean_test_score(best,self%refit_metric_)
    else
      best=0
    end if
    if(best>0) then
      self%best_index_=best;self%best_params_=candidates(best)
    end if
    if(self%refit) then
      call require(best>0,'search refit did not select a candidate')
      call system_clock(start)
      call train_candidate(self,model,candidates(best),x,yr,yi,sample_weight)
      call move_alloc(model,self%best_estimator_)
      self%refit_time_=elapsed_clock(start)
      if(present(yi)) self%classes_=unique_labels(yi)
    end if
    self%fitted_=.true.
  end subroutine
  subroutine mean_std(values,mean,std)
    real(dp), intent(in) :: values(:)
    real(dp), intent(out) :: mean,std
    real(dp) :: deviations(size(values)),d
    integer :: i
    mean=ieee_mean(values)
    do i=1,size(values)
      d=ieee_difference(values(i),mean);deviations(i)=ieee_product(d,d)
    end do
    std=sqrt(ieee_mean(deviations))
  end subroutine
  function ranks(scores) result(rank)
    real(dp), intent(in) :: scores(:)
    integer :: rank(size(scores)),i
    real(dp) :: mapped(size(scores)),worst
    rank=1;if(all(ieee_is_nan(scores))) return
    ! Materialize a NaN-free reduction input: optimized masked MINVAL can
    ! compare masked-out NaNs while the main program traps invalid operations.
    mapped=scores
    do i=1,size(scores)
      if(ieee_is_nan(mapped(i))) mapped(i)=ieee_value(0._dp,ieee_positive_inf)
    end do
    worst=minval(mapped);worst=ieee_difference(worst,1._dp)
    ! Keep finite comparisons separate from NaN restoration: vectorized
    ! conditional expressions may otherwise inspect an excluded NaN.
    do i=1,size(scores)
      if(.not.ieee_is_finite(mapped(i))) mapped(i)=sign(huge(1._dp),mapped(i))
    end do
    do i=1,size(scores)
      if(ieee_is_nan(scores(i))) mapped(i)=worst
    end do
    do i=1,size(scores)
      rank(i)=1+count(mapped>mapped(i))
    end do
  end function
  subroutine format_results(results,return_train)
    type(search_cv_results), intent(inout) :: results
    logical, intent(in) :: return_train
    integer :: i,j,n,m
    n=size(results%params);m=size(results%metric_names)
    allocate(results%mean_test_score(n,m),results%std_test_score(n,m),results%rank_test_score(n,m), &
      results%mean_fit_time(n),results%std_fit_time(n),results%mean_score_time(n),results%std_score_time(n))
    if(return_train) allocate(results%mean_train_score(n,m),results%std_train_score(n,m))
    do i=1,n
      call mean_std(results%fit_time(i,:),results%mean_fit_time(i),results%std_fit_time(i))
      call mean_std(results%score_time(i,:),results%mean_score_time(i),results%std_score_time(i))
      do j=1,m
        call mean_std(results%split_test_score(i,:,j),results%mean_test_score(i,j),results%std_test_score(i,j))
        if(return_train) call mean_std(results%split_train_score(i,:,j), &
          results%mean_train_score(i,j),results%std_train_score(i,j))
      end do
    end do
    do j=1,m
      results%rank_test_score(:,j)=ranks(results%mean_test_score(:,j))
    end do
  end subroutine
  subroutine fitted_for_prediction(self)
    class(grid_search_cv), intent(in) :: self
    call require(self%fitted_,'search is not fitted')
    call require(self%refit.and.allocated(self%best_estimator_),'search prediction requires refit')
  end subroutine
  function transform_mixed(self,x)result(z)
    class(grid_search_cv),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::z
    call fitted_for_prediction(self)
    if(kmeans_supported(self%best_estimator_))then
      z%dense=transform_kmeans_model(self%best_estimator_,x)
    else
      select type(model=>self%best_estimator_)
      class is(rfe)
        z%dense=model%transform(x)
      type is(sequential_feature_selector)
        z%dense=model%transform(x)
      class default
        z=mixed_transform_model(self%best_estimator_,x)
      end select
    end if
  end function
  function search_transform_mixed_mutable(self,x)result(z)
    class(grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(composition_matrix)::input,z
    call fitted_for_prediction(self)
    input%dense=x;z=mutable_transform_model(self%best_estimator_,input)
  end function
  function search_transform_mutable(self,x)result(z)
    class(grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::output
    output=self%transform_mixed_mutable(x)
    call require(allocated(output%dense),'mutable search CSR output requires transform_mixed_mutable')
    call move_alloc(output%dense,z)
  end function
  function transform(self,x)result(z)
    class(grid_search_cv),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    type(composition_matrix)::output
    output=self%transform_mixed(x)
    call require(allocated(output%dense),'search CSR transform result requires transform_mixed')
    call move_alloc(output%dense,z)
  end function
  function inverse_transform(self,x)result(z)
    class(grid_search_cv),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    call fitted_for_prediction(self)
    call require(inverse_supported(self%best_estimator_),'best estimator has no inverse_transform')
    z=inverse_model(self%best_estimator_,x)
  end function
  function score_samples(self,x)result(values)
    class(grid_search_cv),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:)
    type(composition_matrix)::input
    call fitted_for_prediction(self);input%dense=x
    values=model_score_samples(self%best_estimator_,input)
  end function
  function predict(self,x) result(y)
    class(grid_search_cv), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:)
    call require(.not.self%matrix_target_,'matrix search requires predict_matrix')
    call fitted_for_prediction(self);call require(.not.self%classifier_,'search predict requires a regressor')
    y=search_regression(self%best_estimator_,x)
  end function
  function predict_class(self,x) result(y)
    class(grid_search_cv), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: y(:)
    call require(.not.self%matrix_target_,'matrix search requires predict_class_matrix')
    call fitted_for_prediction(self);call require(self%classifier_.or.component_predictor_supported(self%best_estimator_).or.kmeans_supported(self%best_estimator_),'search predict_class requires a classifier')
    y=search_labels(self%best_estimator_,x)
  end function
  function predict_proba(self,x) result(y)
    class(grid_search_cv), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:,:)
    call require(.not.self%matrix_target_,'matrix search confidence output requires matrix_response')
    call fitted_for_prediction(self);call require(self%classifier_.or.component_probability_supported(self%best_estimator_),'search predict_proba requires a classifier')
    y=search_probabilities(self%best_estimator_,x)
  end function
  function decision_function(self,x) result(y)
    class(grid_search_cv), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:,:)
    call require(.not.self%matrix_target_,'matrix search confidence output requires matrix_response')
    call fitted_for_prediction(self);call require(self%classifier_.or.outlier_supported(self%best_estimator_),'search estimator has no decision_function')
    y=search_decisions(self%best_estimator_,x)
  end function
  real(dp) function score_real(self,x,y) result(value)
    class(grid_search_cv), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp),optional,intent(in)::y(:)
    integer, allocatable :: labels(:)
    call require(.not.self%matrix_target_,'matrix search score requires matrix targets')
    call fitted_for_prediction(self)
    call require(self%refit_metric_>0,'search score needs a selected refit metric')
    if(.not.present(y))then
      value=evaluate(self%scorers_(self%refit_metric_),self%best_estimator_,x);return
    end if
    if(self%classifier_) then
      labels=integral_labels(y);value=evaluate(self%scorers_(self%refit_metric_),self%best_estimator_,x,yi=labels)
    else
      value=evaluate(self%scorers_(self%refit_metric_),self%best_estimator_,x,yr=y)
    end if
  end function
  real(dp) function score_integer(self,x,y) result(value)
    class(grid_search_cv), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    value=self%score_real(x,real(y,dp))
  end function

  logical function matrix_classifier_task(self) result(classifier)
    class(grid_search_cv),intent(in)::self
    call require(allocated(self%estimator),'search estimator is unallocated')
    select case(self%task)
    case('auto');classifier=matrix_model_classifier(self%estimator)
    case('classification');classifier=.true.
    case('regression');classifier=.false.
    case default;call require(.false.,'search task must be auto, classification or regression')
    end select
  end function
  function matrix_search_slice(x,rows,train,pairwise) result(values)
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::rows(:),train(:)
    logical,intent(in)::pairwise
    real(dp),allocatable::values(:,:)
    if(pairwise) then
      call require(size(x,1)==size(x,2),'pairwise matrix search requires square X')
      values=x(rows,train)
    else
      values=x(rows,:)
    end if
  end function
  subroutine train_matrix_candidate(self,model,parameters,x,y,rows,train,weights,pairwise)
    class(grid_search_cv),intent(in)::self
    class(*),allocatable,intent(out)::model
    type(parameter_set),intent(in)::parameters
    real(dp),intent(in)::x(:,:),y(:,:)
    integer,intent(in)::rows(:),train(:)
    real(dp),optional,intent(in)::weights(:)
    logical,intent(out)::pairwise
    class(*),allocatable::base
    real(dp),allocatable::features(:,:)
    allocate(model,source=self%estimator);call reset_search_clone(model);call reset_mlp_fit(model)
    if(allocated(self%matrix_base_estimator)) allocate(base,source=self%matrix_base_estimator)
    if(associated(self%set_params_func)) then
      call self%set_params_func(model,parameters)
    else
      call matrix_model_set_params(model,parameters,base)
    end if
    pairwise=self%matrix_pairwise.or.matrix_model_pairwise(model)
    features=matrix_search_slice(x,rows,train,pairwise)
    if(associated(self%matrix_fit_func)) then
      call self%matrix_fit_func(model,features,y,weights)
    else
      call matrix_model_fit(model,features,y,weights,base)
    end if
  end subroutine
  real(dp) function evaluate_matrix_search(self,scorer,model,x,y) result(value)
    class(grid_search_cv),intent(in)::self
    type(search_scorer),intent(in)::scorer
    class(*),intent(in)::model
    real(dp),intent(in)::x(:,:),y(:,:)
    call require(.not.associated(scorer%func),'matrix search cannot call a vector scorer')
    if(scorer%metric%configured())then
      value=scorer%metric%score(model,x,y)
    else if(associated(self%matrix_scorer_func)) then
      value=self%matrix_scorer_func(model,x,y,trim(scorer%name),trim(scorer%scoring))
    else if(scorer%scoring=='auto') then
      value=matrix_model_score(model,x,y)
    else
      value=native_matrix_score(model,x,scorer%scoring,y)
    end if
  end function
  subroutine fit_matrix_core(self,x,y,sample_weight)
    class(grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:),y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(scoring_response_cache)::response_cache
    type(kfold)::splitter
    type(parameter_set),allocatable::candidates(:)
    type(search_cv_results)::empty
    class(*),allocatable::model
    real(dp),allocatable::weights(:),test_x(:,:),train_x(:,:)
    integer,allocatable::labels(:,:),ids(:)
    integer::i,j,k,nc,nf,nm,best
    integer(int64)::start
    logical::pairwise
    call check_xy(x,size(y,1));call require(size(y,2)>0,'matrix search targets must have outputs')
    call require(all(ieee_is_finite(y)),'matrix search targets must be finite')
    call require(self%error_score=='raise','native search supports only error_score=raise')
    call require(.not.associated(self%refit_func).or.self%refit,'search refit callback requires refit=true')
    call require(.not.associated(self%fit_func).and..not.associated(self%scorer_func), &
      'matrix search requires typed matrix callbacks')
    call require(allocated(self%param_grid),'search param_grid is unallocated')
    self%fitted_=.false.;self%classifier_=matrix_classifier_task(self);self%matrix_target_=.true.
    if(self%classifier_) labels=matrix_integer_labels(y)
    self%best_index_=0;self%refit_time_=0
    self%best_score_=ieee_value(0._dp,ieee_quiet_nan);self%best_score_available_=.false.
    self%best_params_=parameter_set();self%cv_results_=empty
    if(allocated(self%best_estimator_)) deallocate(self%best_estimator_)
    if(allocated(self%classes_)) deallocate(self%classes_)
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(x,1),'search fit weight count mismatch')
      call require(all(ieee_is_finite(sample_weight)),'search fit weights must be finite')
    end if
    select type(self)
    class is(randomized_search_cv)
      candidates=sample_parameters(self%param_grid,self%n_iter,self%random_state)
    class default
      candidates=enumerate_grids(self%param_grid)
    end select
    call require(size(candidates)>0,'search requires at least one candidate')
    if(allocated(self%cv_splits)) then
      self%folds_=self%cv_splits
    else if(self%classifier_.and.size(y,2)==1) then
      self%folds_=stratified_folds(labels(:,1),self%cv)
    else
      splitter%n_splits=self%cv;self%folds_=splitter%split(size(x,1))
    end if
    call validate_folds(self%folds_,size(x,1));call configure_scorers(self)
    do k=1,size(self%scorers_)
      call require(.not.associated(self%scorers_(k)%func),'matrix search cannot use vector scorer callbacks')
      if(self%scorers_(k)%scoring=='auto'.and..not.self%scorers_(k)%metric%configured().and. &
        .not.associated(self%matrix_scorer_func)) &
        call matrix_model_check_scoring(self%estimator)
    end do
    nc=size(candidates);nf=size(self%folds_);nm=size(self%scorers_)
    self%n_splits_=nf;self%n_features_in_=size(x,2);self%cv_results_%params=candidates
    self%cv_results_%metric_names=self%scorers_%name
    allocate(self%cv_results_%split_test_score(nc,nf,nm),self%cv_results_%fit_time(nc,nf), &
      self%cv_results_%score_time(nc,nf))
    if(self%return_train_score) allocate(self%cv_results_%split_train_score(nc,nf,nm))
    do i=1,nc
      do j=1,nf
        associate(fold=>self%folds_(j))
          if(present(sample_weight)) weights=sample_weight(fold%train)
          call system_clock(start)
          call train_matrix_candidate(self,model,candidates(i),x,y(fold%train,:),fold%train,fold%train,weights,pairwise)
          self%cv_results_%fit_time(i,j)=elapsed_clock(start)
          train_x=matrix_search_slice(x,fold%train,fold%train,pairwise)
          test_x=matrix_search_slice(x,fold%test,fold%train,pairwise)
          call system_clock(start)
          response_cache=scoring_response_cache()
          do k=1,nm
            self%cv_results_%split_test_score(i,j,k)= &
              evaluate_matrix_mutable(self,self%scorers_(k),model,response_cache,test_x,y(fold%test,:))
          end do
          self%cv_results_%score_time(i,j)=elapsed_clock(start)
          if(self%return_train_score) then
            response_cache=scoring_response_cache()
            do k=1,nm
              self%cv_results_%split_train_score(i,j,k)= &
                evaluate_matrix_mutable(self,self%scorers_(k),model,response_cache,train_x,y(fold%train,:))
            end do
          end if
        end associate
      end do
    end do
    call format_results(self%cv_results_,self%return_train_score)
    if(associated(self%refit_func)) then
      best=self%refit_func(self%cv_results_)
      call require(best>=1.and.best<=nc,'search refit callback index out of bounds')
    else if(self%refit_metric_>0.and.(self%refit.or..not.self%multimetric_)) then
      best=minloc(self%cv_results_%rank_test_score(:,self%refit_metric_),dim=1)
      self%best_score_available_=.true.;self%best_score_=self%cv_results_%mean_test_score(best,self%refit_metric_)
    else
      best=0
    end if
    if(best>0) then
      self%best_index_=best;self%best_params_=candidates(best)
    end if
    if(self%refit) then
      call require(best>0,'search refit did not select a candidate')
      ids=[(j,j=1,size(x,1))];call system_clock(start)
      call train_matrix_candidate(self,model,candidates(best),x,y,ids,ids,sample_weight,pairwise)
      call move_alloc(model,self%best_estimator_);self%refit_time_=elapsed_clock(start)
    end if
    self%fitted_=.true.
  end subroutine
  function predict_matrix(self,x) result(y)
    class(grid_search_cv),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::y(:,:)
    type(matrix_search_prediction)::response
    call fitted_for_prediction(self);call require(self%matrix_target_,'predict_matrix requires matrix-target search')
    response=self%matrix_response(x,'predict')
    call require(allocated(response%values).and..not.allocated(response%outputs),'predict_matrix requires an array response')
    y=response%values
  end function
  function predict_class_matrix(self,x) result(y)
    class(grid_search_cv),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::y(:,:)
    call fitted_for_prediction(self);call require(self%classifier_,'predict_class_matrix requires a classifier')
    y=matrix_integer_labels(self%predict_matrix(x))
  end function
  function matrix_response(self,x,method) result(value)
    class(grid_search_cv),intent(in)::self
    real(dp),intent(in)::x(:,:)
    character(*),intent(in)::method
    type(matrix_search_prediction)::value
    call fitted_for_prediction(self);call require(self%matrix_target_,'matrix_response requires matrix-target search')
    if(associated(self%matrix_response_func)) then
      value=self%matrix_response_func(self%best_estimator_,x,method)
    else
      value=matrix_model_response(self%best_estimator_,x,method)
    end if
  end function
  subroutine fit_real_matrix(self,x,y,sample_weight)
    class(grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call fit_matrix_core(self,x,y,sample_weight)
  end subroutine
  real(dp) function score_real_matrix(self,x,y) result(value)
    class(grid_search_cv),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    call fitted_for_prediction(self)
    call require(self%matrix_target_,'matrix score requires matrix-target search')
    call require(self%refit_metric_>0,'search score needs a selected refit metric')
    value=evaluate_matrix_search(self,self%scorers_(self%refit_metric_),self%best_estimator_,x,y)
  end function
  subroutine fit_integer_matrix(self,x,y,sample_weight)
    class(grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call fit_matrix_core(self,x,real(y,dp),sample_weight)
  end subroutine
  real(dp) function score_integer_matrix(self,x,y) result(value)
    class(grid_search_cv),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    call fitted_for_prediction(self)
    call require(self%matrix_target_,'matrix score requires matrix-target search')
    call require(self%refit_metric_>0,'search score needs a selected refit metric')
    value=evaluate_matrix_search(self,self%scorers_(self%refit_metric_),self%best_estimator_,x,real(y,dp))
  end function
  subroutine fit_logical_matrix(self,x,y,sample_weight)
    class(grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    logical,intent(in)::y(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call fit_matrix_core(self,x,merge(1._dp,0._dp,y),sample_weight)
  end subroutine
  real(dp) function score_logical_matrix(self,x,y) result(value)
    class(grid_search_cv),intent(in)::self
    real(dp),intent(in)::x(:,:)
    logical,intent(in)::y(:,:)
    call fitted_for_prediction(self)
    call require(self%matrix_target_,'matrix score requires matrix-target search')
    call require(self%refit_metric_>0,'search score needs a selected refit metric')
    value=evaluate_matrix_search(self,self%scorers_(self%refit_metric_),self%best_estimator_,x,merge(1._dp,0._dp,y))
  end function

  real(dp)function unused_response_metric(y,response,kwargs,sample_weight)result(value)
    real(dp),intent(in)::y(:,:)
    type(metric_response),intent(in)::response
    type(parameter_set),intent(in)::kwargs
    real(dp),optional,intent(in)::sample_weight(:)
    value=0
  end function
  function response_processor(scorer)result(processor)
    type(search_scorer),intent(in)::scorer
    type(metric_scorer)::processor
    type(parameter_set)::kwargs
    if(scorer%metric%configured())then
      processor=scorer%metric;return
    end if
    if(scorer%scoring=='average_precision')then
      allocate(kwargs%items(1));kwargs%items(1)%name='pos_label';kwargs%items(1)%value=param(1)
    end if
    if(is_matrix_response_scorer(scorer%scoring))then
      if(scorer%scoring=='roc_auc'.or.scorer%scoring=='average_precision'.or.scorer%scoring=='top_k_accuracy')then
        processor=make_scorer(unused_response_metric,[character(24)::'decision_function','predict_proba'],kwargs=kwargs)
      else
        processor=make_scorer(unused_response_metric,'predict_proba',kwargs=kwargs)
      end if
    else
      processor=make_scorer(unused_response_metric,'predict',kwargs=kwargs)
    end if
  end function
  function cached_pipeline_response(processor,model,x,cache)result(response)
    type(metric_scorer),intent(in)::processor
    class(*),intent(inout)::model
    real(dp),intent(in)::x(:,:)
    type(scoring_response_cache),intent(inout)::cache
    type(metric_response)::raw,response
    type(composition_matrix)::input
    character(:),allocatable::method
    integer::slot
    method=processor%selected_method(model)
    select case(method)
    case('predict');slot=1
    case('predict_proba');slot=2
    case('decision_function');slot=3
    case default;call require(.false.,'unsupported mutable scorer response method')
    end select
    if(.not.cache%ready(slot))then
      input%dense=x
      select type(model)
      class is(dense_transformer);raw=model%bridge_response_mutable(input,method)
      type is(transformed_target_regressor);raw=model%bridge_response_mutable(input,method)
      class default;call require(.false.,'unsupported mutable response owner')
      end select
      ! Source _cached_call caches the first processed response per method,
      ! including its first scorer's positive-label choice.
      cache%response(slot)=processor%prepare_response(model,x,raw)
      cache%ready(slot)=.true.
    end if
    response=cache%response(slot)
  end function
  real(dp)function named_prepared_score(model,x,scoring,response,yr,yi)result(value)
    class(*),intent(in)::model
    real(dp),intent(in)::x(:,:)
    character(*),intent(in)::scoring
    type(metric_response),intent(in)::response
    real(dp),optional,intent(in)::yr(:)
    integer,optional,intent(in)::yi(:)
    real(dp),allocatable::target(:)
    integer,allocatable::observed(:),predicted(:)
    call require(known_scorer(scoring),'unsupported native named scorer')
    call require(present(yr).neqv.present(yi),'search scoring requires exactly one target')
    if(is_clustering_scorer(scoring))then
      call require(allocated(response%values),'clustering scorer requires a prediction array')
      call require(size(response%values,2)==1,'clustering scorer requires rank-one predictions')
      if(present(yr))then
        value=named_clustering_score(scoring,yr,response%values(:,1))
      else
        value=named_clustering_score(scoring,yi,response%values(:,1))
      endif
      return
    endif
    if(is_regression_scorer(scoring))then
      if(present(yr))then
        target=yr
      else
        target=real(yi,dp)
      end if
      value=named_regression_score(scoring,target,response%values(:,1));return
    end if
    if(present(yi))then
      observed=yi
    else
      observed=integral_labels(yr)
    end if
    if(outlier_supported(model).and.any(scoring==[character(24)::'roc_auc','average_precision']))then
      if(scoring=='roc_auc')then
        value=roc_auc_score(observed,response%values(:,1))
      else
        value=average_precision_score(observed,response%values(:,1))
      end if
      return
    end if
    if(is_matrix_response_scorer(scoring))then
      call require(search_classifier(model),'probability/decision scorer requires a classifier')
      value=matrix_response_score(model,x,scoring,reshape(observed,[size(observed),1]),prepared_response=response)
    else
      predicted=integral_labels(response%values(:,1));value=named_label_score(scoring,observed,predicted)
    end if
  end function
  real(dp)function evaluate_mutable(scorer,model,cache,x,yr,yi)result(value)
    type(search_scorer),intent(in)::scorer
    class(*),intent(inout)::model
    type(scoring_response_cache),intent(inout)::cache
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::yr(:)
    integer,optional,intent(in)::yi(:)
    type(metric_scorer)::processor
    type(metric_response)::response
    type(composition_matrix)::input
    select type(model)
    type is(transformed_target_regressor)
      if(associated(scorer%func).and..not.scorer%metric%configured())then
        value=evaluate(scorer,model,x,yr,yi);return
      end if
      input%dense=x
      if(.not.scorer%metric%configured().and.scorer%scoring=='auto')then
        if(present(yi))then
          value=model%bridge_score_mutable(input,reshape(real(yi,dp),[size(yi),1]),vector_target=.true.)
        else if(present(yr))then
          value=model%bridge_score_mutable(input,reshape(yr,[size(yr),1]),vector_target=.true.)
        else
          value=model%bridge_score_mutable(input)
        end if
        return
      end if
      processor=response_processor(scorer);response=cached_pipeline_response(processor,model,x,cache)
      if(scorer%metric%configured())then
        call require(present(yr).neqv.present(yi),'metric scorer requires targets')
        if(present(yr))then
          value=scorer%metric%score_response(yr,response)
        else
          value=scorer%metric%score_response(yi,response)
        end if
      else
        value=named_prepared_score(model,x,scorer%scoring,response,yr,yi)
      end if
    class is(dense_transformer)
      if(associated(scorer%func).and..not.scorer%metric%configured())then
        value=evaluate(scorer,model,x,yr,yi);return
      end if
      input%dense=x
      if(.not.scorer%metric%configured().and.scorer%scoring=='auto')then
        if(present(yi))then
          value=model%bridge_score_mutable(input,reshape(real(yi,dp),[size(yi),1]),vector_target=.true.)
        else if(present(yr))then
          value=model%bridge_score_mutable(input,reshape(yr,[size(yr),1]),vector_target=.true.)
        else
          value=model%bridge_score_mutable(input)
        end if
        return
      end if
      processor=response_processor(scorer);response=cached_pipeline_response(processor,model,x,cache)
      if(scorer%metric%configured())then
        call require(present(yr).neqv.present(yi),'metric scorer requires targets')
        if(present(yr))then
          value=scorer%metric%score_response(yr,response)
        else
          value=scorer%metric%score_response(yi,response)
        end if
      else
        value=named_prepared_score(model,x,scorer%scoring,response,yr,yi)
      end if
    class default;value=evaluate(scorer,model,x,yr,yi)
    end select
  end function
  real(dp)function evaluate_matrix_mutable(self,scorer,model,cache,x,y)result(value)
    class(grid_search_cv),intent(in)::self
    type(search_scorer),intent(in)::scorer
    class(*),intent(inout)::model
    type(scoring_response_cache),intent(inout)::cache
    real(dp),intent(in)::x(:,:),y(:,:)
    type(metric_scorer)::processor
    type(metric_response)::response
    type(composition_matrix)::input
    select type(model)
    type is(transformed_target_regressor)
      if(associated(self%matrix_scorer_func).and..not.scorer%metric%configured())then
        value=evaluate_matrix_search(self,scorer,model,x,y);return
      end if
      call require(.not.associated(scorer%func),'matrix search cannot call a vector scorer')
      input%dense=x
      if(.not.scorer%metric%configured().and.scorer%scoring=='auto')then
        value=model%bridge_score_mutable(input,y,vector_target=.false.);return
      end if
      processor=response_processor(scorer);response=cached_pipeline_response(processor,model,x,cache)
      if(scorer%metric%configured())then
        value=scorer%metric%score_response(y,response)
      else
        value=native_matrix_score(model,x,scorer%scoring,y,prepared_response=response)
      end if
    class is(dense_transformer)
      if(associated(self%matrix_scorer_func).and..not.scorer%metric%configured())then
        value=evaluate_matrix_search(self,scorer,model,x,y);return
      end if
      call require(.not.associated(scorer%func),'matrix search cannot call a vector scorer')
      input%dense=x
      if(.not.scorer%metric%configured().and.scorer%scoring=='auto')then
        value=model%bridge_score_mutable(input,y,vector_target=.false.);return
      end if
      processor=response_processor(scorer);response=cached_pipeline_response(processor,model,x,cache)
      if(scorer%metric%configured())then
        value=scorer%metric%score_response(y,response)
      else
        value=native_matrix_score(model,x,scorer%scoring,y,prepared_response=response)
      end if
    class default;value=evaluate_matrix_search(self,scorer,model,x,y)
    end select
  end function

  real(dp) function score_real_mutable(self,x,y) result(value)
    class(grid_search_cv), intent(inout) :: self
    type(scoring_response_cache)::cache
    real(dp), intent(in) :: x(:,:)
    real(dp),optional,intent(in)::y(:)
    integer, allocatable :: labels(:)
    cache=scoring_response_cache()
    call require(.not.self%matrix_target_,'matrix search score requires matrix targets')
    call fitted_for_prediction(self)
    call require(self%refit_metric_>0,'search score needs a selected refit metric')
    if(.not.present(y))then
      value=evaluate_mutable(self%scorers_(self%refit_metric_),self%best_estimator_,cache,x);return
    end if
    if(self%classifier_) then
      labels=integral_labels(y);value=evaluate_mutable(self%scorers_(self%refit_metric_),self%best_estimator_,cache,x,yi=labels)
    else
      value=evaluate_mutable(self%scorers_(self%refit_metric_),self%best_estimator_,cache,x,yr=y)
    end if
  end function
  real(dp) function score_integer_mutable(self,x,y) result(value)
    class(grid_search_cv), intent(inout) :: self
    type(scoring_response_cache)::cache
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    value=self%score_real_mutable(x,real(y,dp))
  end function
  real(dp) function score_real_matrix_mutable(self,x,y) result(value)
    class(grid_search_cv),intent(inout)::self
    type(scoring_response_cache)::cache
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:,:)
    cache=scoring_response_cache()
    call fitted_for_prediction(self)
    call require(self%matrix_target_,'matrix score requires matrix-target search')
    call require(self%refit_metric_>0,'search score needs a selected refit metric')
    value=evaluate_matrix_mutable(self,self%scorers_(self%refit_metric_),self%best_estimator_,cache,x,y)
  end function
  real(dp) function score_integer_matrix_mutable(self,x,y) result(value)
    class(grid_search_cv),intent(inout)::self
    type(scoring_response_cache)::cache
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:,:)
    cache=scoring_response_cache()
    call fitted_for_prediction(self)
    call require(self%matrix_target_,'matrix score requires matrix-target search')
    call require(self%refit_metric_>0,'search score needs a selected refit metric')
    value=evaluate_matrix_mutable(self,self%scorers_(self%refit_metric_),self%best_estimator_,cache,x,real(y,dp))
  end function
  real(dp) function score_logical_matrix_mutable(self,x,y) result(value)
    class(grid_search_cv),intent(inout)::self
    type(scoring_response_cache)::cache
    real(dp),intent(in)::x(:,:)
    logical,intent(in)::y(:,:)
    cache=scoring_response_cache()
    call fitted_for_prediction(self)
    call require(self%matrix_target_,'matrix score requires matrix-target search')
    call require(self%refit_metric_>0,'search score needs a selected refit metric')
    value=evaluate_matrix_mutable(self,self%scorers_(self%refit_metric_),self%best_estimator_,cache,x,merge(1._dp,0._dp,y))
  end function
  function predict_mutable(self,x) result(y)
    class(grid_search_cv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:)
    call require(.not.self%matrix_target_,'matrix search requires predict_matrix')
    call fitted_for_prediction(self);call require(.not.self%classifier_,'search predict requires a regressor')
        select type(model=>self%best_estimator_)
    type is(pipeline);y=model%predict_mutable(x)
    type is(frozen_estimator);y=model%predict_mutable(x)
    type is(transformed_target_regressor);y=model%predict_mutable(x)
    class default;y=search_regression(self%best_estimator_,x)
    end select
  end function
  function predict_class_mutable(self,x) result(y)
    class(grid_search_cv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: y(:)
    call require(.not.self%matrix_target_,'matrix search requires predict_class_matrix')
    call fitted_for_prediction(self);call require(self%classifier_.or.component_predictor_supported(self%best_estimator_).or.kmeans_supported(self%best_estimator_),'search predict_class requires a classifier')
        select type(model=>self%best_estimator_)
    type is(pipeline);y=model%predict_class_mutable(x)
    type is(frozen_estimator);y=model%predict_class_mutable(x)
    class default;y=search_labels(self%best_estimator_,x)
    end select
  end function
  function predict_proba_mutable(self,x) result(y)
    class(grid_search_cv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:,:)
    call require(.not.self%matrix_target_,'matrix search confidence output requires matrix_response')
    call fitted_for_prediction(self);call require(self%classifier_.or.component_probability_supported(self%best_estimator_),'search predict_proba requires a classifier')
        select type(model=>self%best_estimator_)
    type is(pipeline);y=model%predict_proba_mutable(x)
    type is(frozen_estimator);y=model%predict_proba_mutable(x)
    class default;y=search_probabilities(self%best_estimator_,x)
    end select
  end function
  function decision_function_mutable(self,x) result(y)
    class(grid_search_cv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:,:)
    call require(.not.self%matrix_target_,'matrix search confidence output requires matrix_response')
    call fitted_for_prediction(self);call require(self%classifier_,'search decision_function requires a classifier')
        select type(model=>self%best_estimator_)
    type is(pipeline);y=model%decision_function_mutable(x)
    type is(frozen_estimator);y=model%decision_function_mutable(x)
    class default;y=search_decisions(self%best_estimator_,x)
    end select
  end function
  function predict_matrix_mutable(self,x) result(y)
    class(grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::y(:,:)
    type(matrix_search_prediction)::response
    call fitted_for_prediction(self);call require(self%matrix_target_,'predict_matrix requires matrix-target search')
    response=self%matrix_response_mutable(x,'predict')
    call require(allocated(response%values).and..not.allocated(response%outputs),'predict_matrix requires an array response')
    y=response%values
  end function
  function predict_class_matrix_mutable(self,x) result(y)
    class(grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,allocatable::y(:,:)
    call fitted_for_prediction(self);call require(self%classifier_,'predict_class_matrix requires a classifier')
    y=matrix_integer_labels(self%predict_matrix_mutable(x))
  end function
  function matrix_response_mutable(self,x,method) result(value)
    class(grid_search_cv),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    character(*),intent(in)::method
    type(matrix_search_prediction)::value
    call fitted_for_prediction(self);call require(self%matrix_target_,'matrix_response requires matrix-target search')
    if(associated(self%matrix_response_func)) then
      value=self%matrix_response_func(self%best_estimator_,x,method)
    else
      select type(model=>self%best_estimator_)
      type is(pipeline)
        if(method=='predict'.and..not.self%classifier_)then
          value%values=model%predict_matrix_mutable(x);value%vector_response=.false.
        else
          value=model%response_matrix_mutable(x,method)
        end if
      type is(frozen_estimator);value=model%response_matrix_mutable(x,method)
      type is(transformed_target_regressor)
        block
          type(composition_matrix)::input
          input%dense=x;value=model%bridge_response_mutable(input,method)
        end block
      class default;value=matrix_model_response(model,x,method)
      end select
    end if
  end function
end module
