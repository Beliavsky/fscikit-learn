! Native adaptation of sklearn 1.6.1 feature_selection/_rfe.py (BSD-3-Clause).
module sklearn_recursive_selection
  use sklearn_common
  use sklearn_linear_model, only: linear_regression,logistic_regression,elastic_net,ransac_regressor
  use sklearn_sgd_clone,only:reset_sgd_fit
  use sklearn_model_selection, only: kfold,index_split
  use sklearn_fold_splitters,only:stratified_kfold
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc,csc_from_csr,csr_active_prefix
  use sklearn_sparse_indexing,only:csr_columns
  use sklearn_libsvm_sparse,only:sparse_rows
  use sklearn_sparse_leaf_dispatch,only:sparse_leaf_supported
  use sklearn_numpy_ordering,only:numpy_argsort
  use sklearn_ieee_math,only:ieee_product,ieee_total,ieee_quotient,ieee_difference,ieee_argmax
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: rfe,rfecv,rfecv_results
  type :: rfecv_results
    integer, allocatable :: n_features(:)
    real(dp), allocatable :: mean_test_score(:),std_test_score(:),split_test_score(:,:)
  end type
  type :: rfe
    integer :: n_features_to_select=0,n_features_=0,n_features_in_=0
    real(dp) :: step=1
    logical, allocatable :: support_(:)
    integer, allocatable :: ranking_(:)
    class(linear_regression), allocatable :: regression_estimator_
    type(logistic_regression), allocatable :: classifier_estimator_
  contains
    procedure :: fit_regression=>rfe_reg_fit
    procedure :: fit_classification=>rfe_class_fit
    procedure::fit_csr_regression=>rfe_csr_reg_fit,fit_csr_classification=>rfe_csr_class_fit
    procedure::fit_csc_regression=>rfe_csc_reg_fit,fit_csc_classification=>rfe_csc_class_fit
    generic :: fit=>fit_regression,fit_classification,fit_csr_regression,fit_csr_classification,fit_csc_regression,fit_csc_classification
    procedure :: fit_transform_regression=>rfe_reg_fit_transform
    procedure :: fit_transform_classification=>rfe_class_fit_transform
    procedure::ft_csr_regression=>rfe_csr_reg_ft,ft_csr_classification=>rfe_csr_class_ft
    procedure::ft_csc_regression=>rfe_csc_reg_ft,ft_csc_classification=>rfe_csc_class_ft
    generic :: fit_transform=>fit_transform_regression,fit_transform_classification,ft_csr_regression,ft_csr_classification,ft_csc_regression,ft_csc_classification
    procedure::transform_dense=>rfe_transform,transform_csr=>rfe_transform_csr,transform_csc=>rfe_transform_csc
    generic::transform=>transform_dense,transform_csr,transform_csc
    procedure::inverse_transform_dense=>rfe_inverse,inverse_transform_csr=>rfe_inverse_csr,inverse_transform_csc=>rfe_inverse_csc
    generic::inverse_transform=>inverse_transform_dense,inverse_transform_csr,inverse_transform_csc
    procedure :: get_support=>rfe_support
    procedure::get_support_indices=>rfe_indices
    procedure::predict_dense=>rfe_predict,predict_csr=>rfe_predict_csr,predict_csc=>rfe_predict_csc
    generic::predict=>predict_dense,predict_csr,predict_csc
    procedure::predict_classes_dense=>rfe_predict_classes,predict_classes_csr=>rfe_predict_classes_csr,predict_classes_csc=>rfe_predict_classes_csc
    generic::predict_classes=>predict_classes_dense,predict_classes_csr,predict_classes_csc
    procedure::predict_proba_dense=>rfe_proba,predict_proba_csr=>rfe_proba_csr,predict_proba_csc=>rfe_proba_csc
    generic::predict_proba=>predict_proba_dense,predict_proba_csr,predict_proba_csc
    procedure::decision_function_dense=>rfe_decision,decision_function_csr=>rfe_decision_csr,decision_function_csc=>rfe_decision_csc
    generic::decision_function=>decision_function_dense,decision_function_csr,decision_function_csc
    procedure :: score_regression=>rfe_reg_score
    procedure :: score_classification=>rfe_class_score
    procedure::score_csr_regression=>rfe_csr_reg_score,score_csr_classification=>rfe_csr_class_score
    procedure::score_csc_regression=>rfe_csc_reg_score,score_csc_classification=>rfe_csc_class_score
    generic :: score=>score_regression,score_classification,score_csr_regression,score_csr_classification, &
      score_csc_regression,score_csc_classification
  end type
  type, extends(rfe) :: rfecv
    integer :: min_features_to_select=1,cv=5
    type(rfecv_results) :: cv_results_
  contains
    procedure :: fit_regression=>rfecv_reg_fit
    procedure :: fit_classification=>rfecv_class_fit
    procedure::fit_csr_regression=>rfecv_csr_reg_fit,fit_csr_classification=>rfecv_csr_class_fit
    procedure::fit_csc_regression=>rfecv_csc_reg_fit,fit_csc_classification=>rfecv_csc_class_fit
  end type
contains
  integer function elimination_step(self,p) result(width)
    class(rfe), intent(in) :: self
    integer, intent(in) :: p
    call require(ieee_is_finite(self%step),'nonfinite RFE step')
    call require(self%step>0,'RFE step must be positive')
    if(self%step<1) then
      width=max(1,int(self%step*p))
    else
      width=int(min(self%step,real(p,dp)))
    end if
  end function
  integer function selection_target(self,p) result(target)
    class(rfe), intent(in) :: self
    integer, intent(in) :: p
    call require(self%n_features_to_select>=0,'RFE feature count must be nonnegative')
    target=self%n_features_to_select
    if(target==0) target=p/2
    target=min(target,p)
  end function
  subroutine rfe_reg_fit(self,x,y,estimator)
    class(rfe), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    class(linear_regression), intent(in) :: estimator
    call run_elimination(self,x,selection_target(self,size(x,2)),yr=y,reg=estimator)
  end subroutine
  subroutine rfe_class_fit(self,x,y,estimator)
    class(rfe), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    type(logistic_regression), intent(in) :: estimator
    call run_elimination(self,x,selection_target(self,size(x,2)),yc=y,clf=estimator)
  end subroutine
  subroutine run_elimination(self,x,target,yr,yc,reg,clf,test_x,test_yr,test_yc,path,counts,stored,test_stored)
    class(rfe), intent(inout) :: self
    real(dp),optional, intent(in) :: x(:,:)
    integer, intent(in) :: target
    real(dp), intent(in), optional :: yr(:),test_x(:,:),test_yr(:)
    integer, intent(in), optional :: yc(:),test_yc(:)
    class(linear_regression), intent(in), optional :: reg
    type(logistic_regression), intent(in), optional :: clf
    real(dp), allocatable, intent(out), optional :: path(:)
    integer, allocatable, intent(out), optional :: counts(:)
    real(dp), allocatable :: importance(:)
    integer, allocatable :: ids(:),features(:),order(:)
    integer :: p,width,nstage,stage,drop,j,n,k
    type(csr_matrix),optional,intent(in)::stored,test_stored
    type(csr_matrix)::design,query
    if(present(stored))then
      call stored%validate();p=stored%n_cols;n=stored%n_rows
      call require(n>0.and.p>0,'X must be nonempty')
      call require(all(ieee_is_finite(stored%data)),'X contains NaN or infinity')
      if(present(reg))call require(sparse_leaf_supported(reg,.false.),'RFE estimator has no native sparse fit')
    else
      call check_x(x);p=size(x,2);n=size(x,1)
    endif
    call require(p>=2,'RFE requires at least two input features')
    width=elimination_step(self,p)
    if(present(yr)) then
      call require(n==size(yr),'X and y sample counts differ');call check_x(reshape(yr,[size(yr),1]))
    else
      call require(n==size(yc),'X and y sample counts differ')
    end if
    if(allocated(self%regression_estimator_)) deallocate(self%regression_estimator_)
    if(allocated(self%classifier_estimator_)) deallocate(self%classifier_estimator_)
    self%n_features_in_=p; self%support_=[( .true.,j=1,p)]; self%ranking_=[(1,j=1,p)]
    ids=[(j,j=1,p)]; nstage=(p-target+width-1)/width+1
    if(present(path)) allocate(path(nstage))
    if(present(counts)) allocate(counts(nstage))
    do stage=1,nstage
      features=pack(ids,self%support_)
      if(present(reg)) then
        if(allocated(self%regression_estimator_)) deallocate(self%regression_estimator_)
        allocate(self%regression_estimator_,source=reg)
        call reset_sgd_fit(self%regression_estimator_)
        if(present(stored))then
          design=csr_columns(stored,features);call self%regression_estimator_%fit(design,yr)
          if(present(path))then
            query=csr_columns(test_stored,features);path(stage)=self%regression_estimator_%score(query,test_yr)
          endif
        else
          call self%regression_estimator_%fit(x(:,features),yr)
          if(present(path))path(stage)=self%regression_estimator_%score(test_x(:,features),test_yr)
        endif
      else
        if(allocated(self%classifier_estimator_)) deallocate(self%classifier_estimator_)
        allocate(self%classifier_estimator_,source=clf)
        call reset_sgd_fit(self%classifier_estimator_)
        if(present(stored))then
          design=csr_columns(stored,features);call self%classifier_estimator_%fit(design,yc)
          if(present(path))then
            query=csr_columns(test_stored,features);path(stage)=self%classifier_estimator_%score(query,test_yc)
          endif
        else
          call self%classifier_estimator_%fit(x(:,features),yc)
          if(present(path))path(stage)=self%classifier_estimator_%score(test_x(:,features),test_yc)
        endif
      end if
      if(present(counts)) counts(stage)=size(features)
      if(size(features)<=target) exit
      ! Source only requests importance for an actual elimination stage.
      if(allocated(importance))deallocate(importance)
      allocate(importance(size(features)))
      if(present(reg))then
        select type(model=>self%regression_estimator_)
        type is(ransac_regressor)
          call require(.false.,'RFE auto importance requires coef_ or feature_importances_')
        end select
        call require(all(ieee_is_finite(self%regression_estimator_%coef_)),'nonfinite RFE coefficient importance')
        do j=1,size(features)
          importance(j)=ieee_product(self%regression_estimator_%coef_(j),self%regression_estimator_%coef_(j))
        enddo
      else
        call require(all(ieee_is_finite(self%classifier_estimator_%coef_)),'nonfinite RFE coefficient importance')
        do j=1,size(features)
          importance(j)=0
          do k=1,size(self%classifier_estimator_%coef_,1)
            importance(j)=ieee_difference(importance(j),-ieee_product(self%classifier_estimator_%coef_(k,j), &
              self%classifier_estimator_%coef_(k,j)))
          enddo
        enddo
      endif
      order=numpy_argsort(importance);drop=min(width,size(features)-target)
      self%support_(features(order(:drop)))=.false.
      where(.not.self%support_) self%ranking_=self%ranking_+1
    end do
    self%n_features_=count(self%support_)
  end subroutine
  subroutine rfecv_reg_fit(self,x,y,estimator)
    class(rfecv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    class(linear_regression), intent(in) :: estimator
    call check_xy(x,size(y)); call check_x(reshape(y,[size(y),1]))
    call require(self%cv>=2.and.self%cv<=size(y),'invalid KFold n_splits')
    call run_cv(self,x,yr=y,reg=estimator)
  end subroutine
  subroutine rfecv_class_fit(self,x,y,estimator)
    class(rfecv), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    type(logistic_regression), intent(in) :: estimator
    call check_xy(x,size(y))
    call require(self%cv>=2.and.self%cv<=size(y),'invalid RFECV classification cv')
    call run_cv(self,x,yc=y,clf=estimator)
  end subroutine
  subroutine run_cv(self,x,yr,yc,reg,clf,stored)
    class(rfecv), intent(inout) :: self
    real(dp),optional, intent(in) :: x(:,:)
    real(dp), intent(in), optional :: yr(:)
    integer, intent(in), optional :: yc(:)
    class(linear_regression), intent(in), optional :: reg
    type(logistic_regression), intent(in), optional :: clf
    type(kfold) :: splitter
    type(index_split), allocatable :: folds(:)
    type(rfe) :: fold_model
    real(dp), allocatable :: path(:),scores(:,:)
    integer, allocatable :: counts(:)
    integer :: p,width,target,stages,i,j,best
    real(dp),allocatable::totals(:),terms(:)
    type(csr_matrix),optional,intent(in)::stored
    type(csr_matrix)::train,test
    if(present(stored))then
      p=stored%n_cols
    else
      p=size(x,2)
    endif
    call require(p>=2,'RFE requires at least two input features')
    call require(self%min_features_to_select>=1,'RFECV minimum feature count must be positive')
    width=elimination_step(self,p); target=min(p,self%min_features_to_select)
    stages=(p-target+width-1)/width+1; allocate(scores(stages,self%cv))
    if(present(reg)) then
      splitter%n_splits=self%cv; folds=splitter%split(size(yr))
    else
      folds=classification_folds(yc,self%cv)
    end if
    fold_model%step=self%step
    do i=1,self%cv
      if(present(stored))then
        train=sparse_rows(stored,folds(i)%train);test=sparse_rows(stored,folds(i)%test)
        if(present(reg))then
          call run_elimination(fold_model,target=target,stored=train,yr=yr(folds(i)%train),reg=reg, &
            test_stored=test,test_yr=yr(folds(i)%test),path=path,counts=counts)
        else
          call run_elimination(fold_model,target=target,stored=train,yc=yc(folds(i)%train),clf=clf, &
            test_stored=test,test_yc=yc(folds(i)%test),path=path,counts=counts)
        endif
      else if(present(reg)) then
        call run_elimination(fold_model,x(folds(i)%train,:),target,yr=yr(folds(i)%train),reg=reg, &
          test_x=x(folds(i)%test,:),test_yr=yr(folds(i)%test),path=path,counts=counts)
      else
        call run_elimination(fold_model,x(folds(i)%train,:),target,yc=yc(folds(i)%train),clf=clf, &
          test_x=x(folds(i)%test,:),test_yc=yc(folds(i)%test),path=path,counts=counts)
      end if
      scores(:,i)=path(stages:1:-1)
    end do
    self%cv_results_%n_features=counts(stages:1:-1)
    self%cv_results_%split_test_score=scores
    if(allocated(self%cv_results_%mean_test_score))deallocate(self%cv_results_%mean_test_score)
    if(allocated(self%cv_results_%std_test_score))deallocate(self%cv_results_%std_test_score)
    allocate(totals(stages),terms(self%cv))
    allocate(self%cv_results_%mean_test_score(stages),self%cv_results_%std_test_score(stages))
    do j=1,stages
      totals(j)=ieee_total(scores(j,:))
      self%cv_results_%mean_test_score(j)=ieee_quotient(totals(j),real(self%cv,dp))
      do i=1,self%cv
        terms(i)=ieee_difference(scores(j,i),self%cv_results_%mean_test_score(j))
        terms(i)=ieee_product(terms(i),terms(i))
      enddo
      self%cv_results_%std_test_score(j)=sqrt(ieee_quotient(ieee_total(terms),real(self%cv,dp)))
    enddo
    best=ieee_argmax(totals);target=self%cv_results_%n_features(best)
    call run_elimination(self,x,target,yr,yc,reg,clf,stored=stored)
  end subroutine
  function classification_folds(y,n)result(folds)
    integer,intent(in)::y(:),n
    type(index_split),allocatable::folds(:)
    type(stratified_kfold)::splitter
    splitter%n_splits=n;folds=splitter%split(y)
  end function
  function rfe_reg_fit_transform(self,x,y,estimator) result(z)
    class(rfe), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    class(linear_regression), intent(in) :: estimator
    real(dp), allocatable :: z(:,:)
    call self%fit(x,y,estimator); z=self%transform(x)
  end function
  function rfe_class_fit_transform(self,x,y,estimator) result(z)
    class(rfe), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    type(logistic_regression), intent(in) :: estimator
    real(dp), allocatable :: z(:,:)
    call self%fit(x,y,estimator); z=self%transform(x)
  end function
  function rfe_transform(self,x) result(z)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    integer :: j
    call require(allocated(self%support_),'RFE is not fitted'); call check_x(x)
    call require(size(x,2)==size(self%support_),'RFE feature count mismatch')
    z=x(:,pack([(j,j=1,size(x,2))],self%support_))
  end function
  function rfe_inverse(self,x) result(z)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    integer :: j
    call require(allocated(self%support_),'RFE is not fitted'); call check_x(x)
    call require(size(x,2)==count(self%support_),'RFE inverse feature count mismatch')
    allocate(z(size(x,1),size(self%support_))); z=0
    z(:,pack([(j,j=1,size(self%support_))],self%support_))=x
  end function
  function rfe_support(self) result(mask)
    class(rfe), intent(in) :: self
    logical, allocatable :: mask(:)
    call require(allocated(self%support_),'RFE is not fitted'); mask=self%support_
  end function
  function rfe_predict(self,x) result(y)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: y(:)
    call require(allocated(self%regression_estimator_),'RFE has no fitted regression estimator')
    y=self%regression_estimator_%predict(self%transform(x))
  end function
  function rfe_predict_classes(self,x) result(y)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: y(:)
    call require(allocated(self%classifier_estimator_),'RFE has no fitted classifier')
    y=self%classifier_estimator_%predict(self%transform(x))
  end function
  function rfe_proba(self,x) result(prob)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: prob(:,:)
    call require(allocated(self%classifier_estimator_),'RFE has no fitted classifier')
    prob=self%classifier_estimator_%predict_proba(self%transform(x))
  end function
  function rfe_decision(self,x) result(z)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call require(allocated(self%classifier_estimator_),'RFE has no fitted classifier')
    z=self%classifier_estimator_%decision_function(self%transform(x))
  end function
  real(dp) function rfe_reg_score(self,x,y) result(s)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:)
    call check_xy(x,size(y)); call check_x(reshape(y,[size(y),1]))
    call require(allocated(self%regression_estimator_),'RFE has no fitted regression estimator')
    s=self%regression_estimator_%score(self%transform(x),y)
  end function
  real(dp) function rfe_class_score(self,x,y) result(s)
    class(rfe), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    call check_xy(x,size(y))
    call require(allocated(self%classifier_estimator_),'RFE has no fitted classifier')
    s=self%classifier_estimator_%score(self%transform(x),y)
  end function
  function rfe_indices(self)result(ids)
    class(rfe),intent(in)::self
    integer,allocatable::ids(:)
    integer::i
    call require(allocated(self%support_),'RFE is not fitted')
    ids=pack([(i,i=1,size(self%support_))],self%support_)
  end function
  function rfe_transform_csr(self,x)result(z)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z,active
    integer,allocatable::ids(:)
    ids=self%get_support_indices();active=csr_active_prefix(x)
    call require(x%n_rows>0.and.x%n_cols>0,'X must be nonempty')
    call require(x%n_cols==self%n_features_in_,'RFE feature count mismatch')
    call require(all(ieee_is_finite(active%data)),'X contains NaN or infinity')
    z=csr_columns(active,ids)
  end function
  function rfe_transform_csc(self,x)result(z)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::z
    z=self%transform(csr_from_csc(x))
  end function
  function rfe_inverse_csr(self,x)result(z)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csc_matrix)::z
    z=self%inverse_transform(csc_from_csr(x))
  end function
  function rfe_inverse_csc(self,x)result(z)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csc_matrix)::z
    integer,allocatable::ids(:),counts(:)
    integer::i
    ids=self%get_support_indices();call x%validate()
    call require(x%n_cols>0.and.x%n_cols==size(ids),'RFE inverse feature count mismatch')
    allocate(counts(self%n_features_in_));counts=0;counts(ids)=x%indptr(2:)-x%indptr(:x%n_cols)
    z%n_rows=x%n_rows;z%n_cols=self%n_features_in_;allocate(z%indptr(z%n_cols+1));z%indptr(1)=1
    do i=1,z%n_cols;z%indptr(i+1)=z%indptr(i)+counts(i);enddo
    z%data=x%data(:x%nnz());z%indices=x%indices(:x%nnz())
  end function
  subroutine rfe_csr_reg_fit(self,x,y,estimator)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(linear_regression),intent(in)::estimator
    type(csr_matrix)::active
    active=csr_active_prefix(x)
    call run_elimination(self,target=selection_target(self,active%n_cols),stored=active,yr=y,reg=estimator)
  end subroutine
  function rfe_csr_reg_ft(self,x,y,estimator)result(z)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(linear_regression),intent(in)::estimator
    type(csr_matrix)::z
    call self%fit(x,y,estimator);z=self%transform(x)
  end function
  subroutine rfe_csr_class_fit(self,x,y,estimator)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    type(logistic_regression),intent(in)::estimator
    type(csr_matrix)::active
    active=csr_active_prefix(x)
    call run_elimination(self,target=selection_target(self,active%n_cols),stored=active,yc=y,clf=estimator)
  end subroutine
  function rfe_csr_class_ft(self,x,y,estimator)result(z)
    class(rfe),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    type(logistic_regression),intent(in)::estimator
    type(csr_matrix)::z
    call self%fit(x,y,estimator);z=self%transform(x)
  end function
  subroutine rfe_csc_reg_fit(self,x,y,estimator)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(linear_regression),intent(in)::estimator
    type(csr_matrix)::active
    active=csr_from_csc(x)
    call run_elimination(self,target=selection_target(self,active%n_cols),stored=active,yr=y,reg=estimator)
  end subroutine
  function rfe_csc_reg_ft(self,x,y,estimator)result(z)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(linear_regression),intent(in)::estimator
    type(csr_matrix)::z
    call self%fit(x,y,estimator);z=self%transform(x)
  end function
  subroutine rfe_csc_class_fit(self,x,y,estimator)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    type(logistic_regression),intent(in)::estimator
    type(csr_matrix)::active
    active=csr_from_csc(x)
    call run_elimination(self,target=selection_target(self,active%n_cols),stored=active,yc=y,clf=estimator)
  end subroutine
  function rfe_csc_class_ft(self,x,y,estimator)result(z)
    class(rfe),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    type(logistic_regression),intent(in)::estimator
    type(csr_matrix)::z
    call self%fit(x,y,estimator);z=self%transform(x)
  end function
  subroutine rfecv_csr_reg_fit(self,x,y,estimator)
    class(rfecv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(linear_regression),intent(in)::estimator
    type(csr_matrix)::active
    active=csr_active_prefix(x)
    call require(active%n_rows>0.and.active%n_cols>0,'X must be nonempty')
    call require(active%n_rows==size(y),'X and y sample counts differ')
    call require(all(ieee_is_finite(active%data)),'X contains NaN or infinity')
    call require(self%cv>=2.and.self%cv<=size(y),'invalid KFold n_splits')
    call run_cv(self,stored=active,yr=y,reg=estimator)
  end subroutine
  subroutine rfecv_csr_class_fit(self,x,y,estimator)
    class(rfecv),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    type(logistic_regression),intent(in)::estimator
    type(csr_matrix)::active
    active=csr_active_prefix(x)
    call require(active%n_rows>0.and.active%n_cols>0,'X must be nonempty')
    call require(active%n_rows==size(y),'X and y sample counts differ')
    call require(all(ieee_is_finite(active%data)),'X contains NaN or infinity')
    call require(self%cv>=2.and.self%cv<=size(y),'invalid RFECV classification cv')
    call run_cv(self,stored=active,yc=y,clf=estimator)
  end subroutine
  subroutine rfecv_csc_reg_fit(self,x,y,estimator)
    class(rfecv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    class(linear_regression),intent(in)::estimator
    type(csr_matrix)::active
    active=csr_from_csc(x)
    call require(active%n_rows>0.and.active%n_cols>0,'X must be nonempty')
    call require(active%n_rows==size(y),'X and y sample counts differ')
    call require(all(ieee_is_finite(active%data)),'X contains NaN or infinity')
    call require(self%cv>=2.and.self%cv<=size(y),'invalid KFold n_splits')
    call run_cv(self,stored=active,yr=y,reg=estimator)
  end subroutine
  subroutine rfecv_csc_class_fit(self,x,y,estimator)
    class(rfecv),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    type(logistic_regression),intent(in)::estimator
    type(csr_matrix)::active
    active=csr_from_csc(x)
    call require(active%n_rows>0.and.active%n_cols>0,'X must be nonempty')
    call require(active%n_rows==size(y),'X and y sample counts differ')
    call require(all(ieee_is_finite(active%data)),'X contains NaN or infinity')
    call require(self%cv>=2.and.self%cv<=size(y),'invalid RFECV classification cv')
    call run_cv(self,stored=active,yc=y,clf=estimator)
  end subroutine
  function rfe_predict_csr(self,x)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:)
    call require(allocated(self%regression_estimator_),'RFE has no fitted regression estimator')
    value=self%regression_estimator_%predict(self%transform(x))
  end function
  function rfe_predict_csc(self,x)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::value(:)
    value=self%predict(csr_from_csc(x))
  end function
  function rfe_predict_classes_csr(self,x)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::value(:)
    call require(allocated(self%classifier_estimator_),'RFE has no fitted classifier')
    value=self%classifier_estimator_%predict(self%transform(x))
  end function
  function rfe_predict_classes_csc(self,x)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,allocatable::value(:)
    value=self%predict_classes(csr_from_csc(x))
  end function
  function rfe_proba_csr(self,x)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    call require(allocated(self%classifier_estimator_),'RFE has no fitted classifier')
    value=self%classifier_estimator_%predict_proba(self%transform(x))
  end function
  function rfe_proba_csc(self,x)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    value=self%predict_proba(csr_from_csc(x))
  end function
  function rfe_decision_csr(self,x)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    call require(allocated(self%classifier_estimator_),'RFE has no fitted classifier')
    value=self%classifier_estimator_%decision_function(self%transform(x))
  end function
  function rfe_decision_csc(self,x)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::value(:,:)
    value=self%decision_function(csr_from_csc(x))
  end function
  real(dp)function rfe_csr_reg_score(self,x,y)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    call require(x%n_rows==size(y),'X and y sample counts differ')
    call require(allocated(self%regression_estimator_),'RFE has no fitted regression estimator')
    value=self%regression_estimator_%score(self%transform(x),y)
  end function
  real(dp)function rfe_csr_class_score(self,x,y)result(value)
    class(rfe),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    call require(x%n_rows==size(y),'X and y sample counts differ')
    call require(allocated(self%classifier_estimator_),'RFE has no fitted classifier')
    value=self%classifier_estimator_%score(self%transform(x),y)
  end function
  real(dp)function rfe_csc_reg_score(self,x,y)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    value=self%score(csr_from_csc(x),y)
  end function
  real(dp)function rfe_csc_class_score(self,x,y)result(value)
    class(rfe),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    value=self%score(csr_from_csc(x),y)
  end function
end module
