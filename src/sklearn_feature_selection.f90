! VarianceThreshold follows sklearn 1.6.1 and NumPy 2.2.6 (retained BSD notices).
! Sparse selection adapters and IEEE isolation are original MIT integration.
module sklearn_feature_selection
  use sklearn_model_selection_features, only: select_from_model
  use sklearn_mutual_info, only: mutual_info_classif,mutual_info_regression,r_regression
  use sklearn_univariate_selection, only: f_oneway,anova_sample,anova_result, &
    select_percentile,select_fpr,select_fdr,select_fwe,generic_univariate_select, &
    univariate_classification_scores,univariate_regression_scores
  use sklearn_recursive_selection, only: rfe,rfecv,rfecv_results
  use sklearn_sequential_selection, only: sequential_feature_selector
  use sklearn_common
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc,csc_from_csr,csr_active_prefix,validate_compressed_storage
  use sklearn_sparse_moments,only:mean_variance_axis
  use sklearn_sparse_operations,only:min_max_axis
  use sklearn_feature_extraction,only:feature_string
  use sklearn_ieee_math,only:ieee_difference,ieee_product,ieee_quotient
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public :: f_oneway,anova_sample,anova_result
  public :: mutual_info_classif,mutual_info_regression,r_regression
  public :: select_percentile,select_fpr,select_fdr,select_fwe,generic_univariate_select
  public :: univariate_classification_scores,univariate_regression_scores
  public :: rfe,rfecv,rfecv_results
  public :: select_from_model
  public :: sequential_feature_selector
  public :: variance_threshold,select_k_best,f_classif,f_regression,chi2
  type :: variance_threshold
    real(dp) :: threshold=0
    real(dp), allocatable :: variances_(:)
    logical, allocatable :: support_(:)
    integer::n_features_in_=0
    type(feature_string),allocatable::feature_names_in_(:)
  contains
    procedure,private::fit_dense=>variance_fit,fit_csr=>variance_fit_csr,fit_csc=>variance_fit_csc
    generic::fit=>fit_dense,fit_csr,fit_csc
    procedure,private::transform_dense=>variance_transform,transform_csr=>variance_transform_csr,transform_csc=>variance_transform_csc
    generic::transform=>transform_dense,transform_csr,transform_csc
    procedure,private::inverse_dense=>variance_inverse,inverse_csr=>variance_inverse_csr,inverse_csc=>variance_inverse_csc
    generic::inverse_transform=>inverse_dense,inverse_csr,inverse_csc
    procedure,private::fit_transform_dense=>variance_fit_transform_dense,fit_transform_csr=>variance_fit_transform_csr, &
      fit_transform_csc=>variance_fit_transform_csc
    generic::fit_transform=>fit_transform_dense,fit_transform_csr,fit_transform_csc
    procedure::get_feature_names_out=>variance_names
    procedure::get_support_indices=>variance_indices
    procedure :: get_support=>variance_support
  end type
  type,extends(generic_univariate_select)::select_k_best
    integer::k=10
    logical,allocatable::support_(:)
  contains
    procedure::fit_scores=>select_scores_fit
    procedure::get_support=>select_support
  end type
  interface select_k_best
    module procedure k_best_constructor
  end interface
  interface f_classif
    module procedure classif_dense_scores,classif_csr_scores,classif_csc_scores
  end interface
  interface chi2
    module procedure chi2_dense_scores,chi2_csr_scores,chi2_csc_scores
  end interface
  interface f_regression
    module procedure regression_dense_scores,regression_csr_scores,regression_csc_scores
  end interface
contains
  function classif_dense_scores(x,y)result(scores)
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp)::scores(size(x,2))
    real(dp),allocatable::values(:),pvalues(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call univariate_classification_scores(x,y,values,pvalues,'f_classif');scores=values
    call ieee_set_status(status)
  end function
  function classif_csr_scores(x,y)result(scores)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),allocatable::scores(:)
    real(dp),allocatable::values(:),pvalues(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call univariate_classification_scores(x,y,values,pvalues,'f_classif');scores=values
    call ieee_set_status(status)
  end function
  function classif_csc_scores(x,y)result(scores)
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),allocatable::scores(:)
    real(dp),allocatable::values(:),pvalues(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call univariate_classification_scores(x,y,values,pvalues,'f_classif');scores=values
    call ieee_set_status(status)
  end function
  function chi2_dense_scores(x,y)result(scores)
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp)::scores(size(x,2))
    real(dp),allocatable::values(:),pvalues(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call univariate_classification_scores(x,y,values,pvalues,'chi2');scores=values
    call ieee_set_status(status)
  end function
  function chi2_csr_scores(x,y)result(scores)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),allocatable::scores(:)
    real(dp),allocatable::values(:),pvalues(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call univariate_classification_scores(x,y,values,pvalues,'chi2');scores=values
    call ieee_set_status(status)
  end function
  function chi2_csc_scores(x,y)result(scores)
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),allocatable::scores(:)
    real(dp),allocatable::values(:),pvalues(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call univariate_classification_scores(x,y,values,pvalues,'chi2');scores=values
    call ieee_set_status(status)
  end function
  function regression_dense_scores(x,y,center,force_finite)result(scores)
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    logical,optional,intent(in)::center,force_finite
    real(dp)::scores(size(x,2))
    real(dp),allocatable::values(:),pvalues(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call univariate_regression_scores(x,y,values,pvalues,center,force_finite);scores=values
    call ieee_set_status(status)
  end function
  function regression_csr_scores(x,y,center,force_finite)result(scores)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    logical,optional,intent(in)::center,force_finite
    real(dp),allocatable::scores(:)
    real(dp),allocatable::values(:),pvalues(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call univariate_regression_scores(x,y,values,pvalues,center,force_finite);scores=values
    call ieee_set_status(status)
  end function
  function regression_csc_scores(x,y,center,force_finite)result(scores)
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    logical,optional,intent(in)::center,force_finite
    real(dp),allocatable::scores(:)
    real(dp),allocatable::values(:),pvalues(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call univariate_regression_scores(x,y,values,pvalues,center,force_finite);scores=values
    call ieee_set_status(status)
  end function
  recursive real(dp) function variance_pairwise(a)result(value)
    real(dp),intent(in)::a(:)
    real(dp)::lane(8)
    integer::n,i,j,last,split
    n=size(a);value=-0._dp
    if(n<8)then
      do i=1,n;value=ieee_difference(value,-a(i));end do
    else if(n<=128)then
      lane=a(:8);last=n-modulo(n,8)
      do i=9,last,8
        do j=1,8;lane(j)=ieee_difference(lane(j),-a(i+j-1));end do
      end do
      value=ieee_difference(ieee_difference(ieee_difference(lane(1),-lane(2)),-ieee_difference(lane(3),-lane(4))), &
        -ieee_difference(ieee_difference(lane(5),-lane(6)),-ieee_difference(lane(7),-lane(8))))
      do i=last+1,n;value=ieee_difference(value,-a(i));end do
    else
      split=n/2;split=split-modulo(split,8);value=ieee_difference(variance_pairwise(a(:split)),-variance_pairwise(a(split+1:)))
    end if
  end function
  real(dp) function variance_total(a,contiguous)result(value)
    real(dp),intent(in)::a(:)
    logical,intent(in)::contiguous
    integer::i
    value=0
    if(contiguous)then
      value=ieee_difference(value,-variance_pairwise(a))
    else
      do i=1,size(a);value=ieee_difference(value,-a(i));end do
    end if
  end function
  subroutine variance_metadata(self,p,names)
    class(variance_threshold),intent(inout)::self
    integer,intent(in)::p
    type(feature_string),optional,intent(in)::names(:)
    integer::j
    call require(ieee_is_finite(self%threshold),'variance threshold must be finite')
    call require(self%threshold>=0,'variance threshold must be nonnegative')
    self%n_features_in_=p
    if(allocated(self%feature_names_in_))deallocate(self%feature_names_in_)
    if(present(names))then
      call require(size(names)==p,'VarianceThreshold feature name count mismatch')
      do j=1,p;call require(allocated(names(j)%text),'VarianceThreshold feature name is unallocated');end do
      self%feature_names_in_=names
    end if
  end subroutine
  subroutine variance_dense_check(x,finite)
    real(dp),intent(in)::x(:,:)
    logical,intent(in)::finite
    call require(size(x,1)>0.and.size(x,2)>0,'VarianceThreshold X must be nonempty')
    if(finite)call require(all(ieee_is_finite(x).or.ieee_is_nan(x)),'VarianceThreshold input contains infinity')
  end subroutine
  subroutine variance_finish(self,ptp)
    class(variance_threshold),intent(inout)::self
    real(dp),optional,intent(in)::ptp(:)
    integer::j
    if(present(ptp))then
      do j=1,size(ptp)
        if(ieee_is_nan(self%variances_(j)))then
          self%variances_(j)=ptp(j)
        else if(.not.ieee_is_nan(ptp(j)))then
          if(ptp(j)<=self%variances_(j))self%variances_(j)=ptp(j)
        end if
      end do
    end if
    self%support_=self%variances_>self%threshold
    call require(any(ieee_is_finite(self%variances_).and.self%support_),'no feature meets variance threshold')
  end subroutine
  subroutine variance_fit(self,x,feature_names)
    class(variance_threshold),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(ieee_status_type)::status
    real(dp),allocatable::terms(:),ptp(:)
    logical,allocatable::missing(:)
    real(dp)::mean
    integer::i,j,n
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call variance_dense_check(x,.true.);call variance_metadata(self,size(x,2),feature_names)
    if(allocated(self%variances_))deallocate(self%variances_)
    allocate(self%variances_(size(x,2)),ptp(size(x,2)))
    do j=1,size(x,2)
      missing=ieee_is_nan(x(:,j));n=count(.not.missing);terms=x(:,j);where(missing)terms=0
      mean=ieee_quotient(variance_total(terms,size(x,2)==1),real(n,dp))
      do i=1,size(x,1)
        terms(i)=0
        if(.not.missing(i))terms(i)=ieee_product(ieee_difference(x(i,j),mean),ieee_difference(x(i,j),mean))
      end do
      self%variances_(j)=ieee_quotient(variance_total(terms,size(x,2)==1),real(n,dp))
      ptp(j)=ieee_value(0._dp,ieee_quiet_nan)
      if(.not.any(missing))ptp(j)=ieee_difference(maxval(x(:,j)),minval(x(:,j)))
    end do
    if(self%threshold==0)then
      call variance_finish(self,ptp)
    else
      call variance_finish(self)
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine variance_fit_csr(self,x,feature_names)
    class(variance_threshold),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::work
    integer::j
    type(ieee_status_type)::status
    real(dp),allocatable::means(:),low(:),high(:)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
    call require(x%n_rows>0.and.x%n_cols>0,'VarianceThreshold X must be nonempty')
    call require(all(ieee_is_finite(x%data).or.ieee_is_nan(x%data)),'VarianceThreshold input contains infinity')
    call variance_metadata(self,x%n_cols,feature_names);work=csr_active_prefix(x)
    call mean_variance_axis(work,0,means,self%variances_)
    if(self%threshold==0)then
      call min_max_axis(work,0,low,high);high=[(ieee_difference(high(j),low(j)),j=1,size(high))]
      call variance_finish(self,high)
    else
      call variance_finish(self)
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine variance_fit_csc(self,x,feature_names)
    class(variance_threshold),intent(inout)::self
    type(csc_matrix),intent(inout)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(ieee_status_type)::status
    real(dp),allocatable::means(:),low(:),high(:)
    integer::j
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call x%validate();call require(x%n_rows>0.and.x%n_cols>0,'VarianceThreshold X must be nonempty')
    call require(all(ieee_is_finite(x%data).or.ieee_is_nan(x%data)),'VarianceThreshold input contains infinity')
    call variance_metadata(self,x%n_cols,feature_names)
    call mean_variance_axis(x,0,means,self%variances_)
    if(self%threshold==0)then
      call min_max_axis(x,0,low,high);high=[(ieee_difference(high(j),low(j)),j=1,size(high))]
      call variance_finish(self,high)
    else
      call variance_finish(self)
    end if
    call ieee_set_status(status)
  end subroutine
  function subset(x,support) result(z)
    real(dp), intent(in) :: x(:,:)
    logical, intent(in) :: support(:)
    real(dp), allocatable :: z(:,:)
    integer :: indices(size(support)),j
    call check_xy(transpose(x),size(support)); indices=[(j,j=1,size(support))]
    z=x(:,pack(indices,support))
  end function
  function restore(x,support) result(z)
    real(dp), intent(in) :: x(:,:)
    logical, intent(in) :: support(:)
    real(dp), allocatable :: z(:,:)
    integer :: indices(size(support)),j
    call require(size(x,2)==count(support),'inverse feature count mismatch')
    allocate(z(size(x,1),size(support))); z=0; indices=[(j,j=1,size(support))]
    z(:,pack(indices,support))=x
  end function
  function variance_support(self)result(mask)
    class(variance_threshold),intent(in)::self
    logical,allocatable::mask(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%variances_),'variance_threshold is not fitted');mask=self%variances_>self%threshold
    call ieee_set_status(status)
  end function
  function variance_indices(self)result(indices)
    class(variance_threshold),intent(in)::self
    integer,allocatable::indices(:)
    logical,allocatable::mask(:)
    integer::j
    mask=self%get_support();indices=pack([(j,j=1,size(mask))],mask)
  end function
  function variance_names(self,input_features)result(names)
    class(variance_threshold),intent(in)::self
    type(feature_string),optional,intent(in)::input_features(:)
    type(feature_string),allocatable::names(:),all_names(:)
    integer,allocatable::indices(:)
    integer::j
    character(32)::text
    indices=self%get_support_indices()
    if(present(input_features))then
      call require(size(input_features)==size(self%variances_),'VarianceThreshold feature name count mismatch')
      all_names=input_features
      do j=1,size(all_names)
        call require(allocated(all_names(j)%text),'VarianceThreshold feature name is unallocated')
        if(allocated(self%feature_names_in_))call require(all_names(j)%text==self%feature_names_in_(j)%text, &
          'VarianceThreshold feature names differ')
      end do
    else if(allocated(self%feature_names_in_))then
      all_names=self%feature_names_in_
    else
      allocate(all_names(size(self%variances_)))
      do j=1,size(all_names);write(text,'(a,i0)')'x',j-1;all_names(j)%text=trim(text);end do
    end if
    names=all_names(indices)
  end function
  function variance_transform(self,x)result(z)
    class(variance_threshold),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    logical,allocatable::mask(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    mask=self%get_support();call variance_dense_check(x,.false.)
    call require(size(x,2)==size(mask),'VarianceThreshold feature count mismatch')
    z=x(:,self%get_support_indices())
    call ieee_set_status(status)
  end function
  function variance_transform_csr(self,x)result(z)
    class(variance_threshold),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z,work
    logical,allocatable::mask(:)
    integer,allocatable::mapping(:)
    type(ieee_status_type)::status
    integer::i,k,n,j
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    mask=self%get_support();work=csr_active_prefix(x)
    call require(work%n_rows>0.and.work%n_cols>0,'VarianceThreshold X must be nonempty')
    call require(work%n_cols==size(mask),'VarianceThreshold feature count mismatch')
    allocate(mapping(size(mask)));mapping=0;j=0
    do i=1,size(mask);if(mask(i))then;j=j+1;mapping(i)=j;end if;end do
    n=count(mask(work%indices));z%n_rows=work%n_rows;z%n_cols=count(mask)
    allocate(z%indptr(z%n_rows+1),z%indices(n),z%data(n));n=1;z%indptr(1)=1
    do i=1,z%n_rows
      do k=work%indptr(i),work%indptr(i+1)-1
        if(.not.mask(work%indices(k)))cycle
        z%indices(n)=mapping(work%indices(k));z%data(n)=work%data(k);n=n+1
      end do
      z%indptr(i+1)=n
    end do
    call ieee_set_status(status)
  end function
  function variance_transform_csc(self,x)result(z)
    class(variance_threshold),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::z,rows
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    rows=csr_from_csc(x);z=variance_transform_csr(self,rows)
    call ieee_set_status(status)
  end function
  function variance_inverse(self,x)result(z)
    class(variance_threshold),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    logical,allocatable::mask(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    mask=self%get_support();call variance_dense_check(x,.false.)
    call require(all(ieee_is_finite(x)),'VarianceThreshold inverse input must be finite')
    z=restore(x,mask)
    call ieee_set_status(status)
  end function
  function variance_inverse_csc(self,x)result(z)
    class(variance_threshold),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csc_matrix)::z
    logical,allocatable::mask(:)
    type(ieee_status_type)::status
    integer::j,k,n
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    mask=self%get_support();call x%validate()
    call require(count(mask)>0.and.x%n_cols==count(mask),'inverse feature count mismatch')
    z%n_rows=x%n_rows;z%n_cols=size(mask)
    allocate(z%indptr(z%n_cols+1));z%indices=x%indices(:x%nnz());z%data=x%data(:x%nnz());k=1;n=1
    do j=1,size(mask)
      z%indptr(j)=n
      if(mask(j))then
        n=n+x%indptr(k+1)-x%indptr(k);k=k+1
      end if
    end do
    z%indptr(z%n_cols+1)=n
    call ieee_set_status(status)
  end function
  function variance_inverse_csr(self,x)result(z)
    class(variance_threshold),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csc_matrix)::z,columns
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    work=csr_active_prefix(x);columns=csc_from_csr(work);z=variance_inverse_csc(self,columns)
    call ieee_set_status(status)
  end function
  function variance_fit_transform_dense(self,x,feature_names)result(z)
    class(variance_threshold),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::z(:,:)
    call self%fit(x,feature_names);z=self%transform(x)
  end function
  function variance_fit_transform_csr(self,x,feature_names)result(z)
    class(variance_threshold),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,feature_names);z=self%transform(x)
  end function
  function variance_fit_transform_csc(self,x,feature_names)result(z)
    class(variance_threshold),intent(inout)::self
    type(csc_matrix),intent(inout)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,feature_names);z=self%transform(x)
  end function
  function k_best_constructor(k)result(model)
    integer,intent(in)::k
    type(select_k_best)::model
    model%k=k;model%mode='k_best'
  end function
  subroutine select_scores_fit(self,scores,pvalues,feature_names)
    class(select_k_best),intent(inout)::self
    real(dp),intent(in)::scores(:)
    real(dp),optional,intent(in)::pvalues(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    integer::j
    call require(self%k>=0.or.self%k_all,'SelectKBest k must be nonnegative')
    call require(size(scores)>0,'SelectKBest scores must be nonempty')
    self%mode='k_best';self%param=real(self%k,dp)
    self%scores_=scores;self%n_features_in_=size(scores)
    if(allocated(self%pvalues_))deallocate(self%pvalues_)
    if(present(pvalues))then
      call require(size(pvalues)==size(scores),'SelectKBest p-value count mismatch')
      self%pvalues_=pvalues
    end if
    if(allocated(self%feature_names_in_))deallocate(self%feature_names_in_)
    if(present(feature_names))then
      call require(size(feature_names)==size(scores),'SelectKBest feature name count mismatch')
      do j=1,size(feature_names)
        call require(allocated(feature_names(j)%text),'SelectKBest feature name is unallocated')
      end do
      self%feature_names_in_=feature_names
    end if
    self%support_=self%get_support()
  end subroutine
  recursive subroutine select_merge_order(values,order,work,left,right)
    real(dp),intent(in)::values(:)
    integer,intent(inout)::order(:),work(:)
    integer,intent(in)::left,right
    integer::mid,i,j,k
    if(left>=right)return
    mid=left+(right-left)/2
    call select_merge_order(values,order,work,left,mid);call select_merge_order(values,order,work,mid+1,right)
    i=left;j=mid+1
    do k=left,right
      if(i>mid)then
        work(k)=order(j);j=j+1
      else if(j>right)then
        work(k)=order(i);i=i+1
      else if(values(order(i))<=values(order(j)))then
        work(k)=order(i);i=i+1
      else
        work(k)=order(j);j=j+1
      end if
    end do
    order(left:right)=work(left:right)
  end subroutine
  function select_support(self)result(mask)
    class(select_k_best),intent(in)::self
    logical,allocatable::mask(:)
    real(dp),allocatable::clean(:)
    integer,allocatable::order(:),work(:)
    type(ieee_status_type)::status
    integer::p,j,keep
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%scores_),'select_k_best is not fitted')
    call require(self%k>=0.or.self%k_all,'SelectKBest k must be nonnegative')
    p=size(self%scores_);allocate(mask(p));mask=.false.
    if(self%k_all.or.self%k>=p)then
      mask=.true.
    else if(self%k>0)then
      clean=self%scores_
      do j=1,p;if(ieee_is_nan(clean(j)))clean(j)=-huge(1._dp);end do
      order=[(j,j=1,p)];allocate(work(p));call select_merge_order(clean,order,work,1,p)
      keep=min(p,self%k);mask(order(p-keep+1:))=.true.
    end if
    call ieee_set_status(status)
  end function
end module
