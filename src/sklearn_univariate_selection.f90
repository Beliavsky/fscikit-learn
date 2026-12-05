! Univariate selectors and score contracts: sklearn 1.6.1
! feature_selection/_univariate_selection.py, BSD-3-Clause.
! Upstream notice retained in LICENSES/scikit-learn-COPYING.
module sklearn_univariate_selection
  use sklearn_ieee_math,only:ieee_difference,ieee_product,ieee_quotient
  use sklearn_numpy_ordering,only:numpy_argsort
  use sklearn_mutual_info,only:r_regression
  use sklearn_sparse, only: csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc,csc_from_csr,csr_active_prefix,validate_compressed_storage
  use sklearn_feature_extraction,only:feature_string
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_exceptions
  use sklearn_common, only: dp,require,check_x,check_xy,unique_labels,argsort
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan,ieee_is_finite,ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  private
  public :: select_percentile,select_fpr,select_fdr,select_fwe,generic_univariate_select
  public :: univariate_classification_scores,univariate_regression_scores
  public :: f_oneway,anova_sample,anova_result
  ! Owned ragged samples replace Python's variadic argument list.
  type :: anova_sample
    private
    real(dp), allocatable :: values(:,:)
    type(csr_matrix) :: matrix
    logical :: sparse=.false.
  end type
  type :: anova_result
    real(dp), allocatable :: statistic(:),pvalue(:)
  end type
  interface anova_sample
    module procedure anova_dense_sample,anova_sparse_sample
  end interface
  interface f_oneway
    module procedure anova_groups,anova_two_dense,anova_two_sparse
  end interface
  interface univariate_classification_scores
    module procedure classification_scores_dense,classification_scores_csr,classification_scores_csc
  end interface
  interface univariate_regression_scores
    module procedure regression_scores_dense,regression_scores_csr,regression_scores_csc
  end interface
  type :: generic_univariate_select
    real(dp) :: alpha=.05_dp,percentile=10,param=1.e-5_dp
    integer :: n_features_in_=0
    character(16) :: mode='percentile',score_func='auto'
    logical :: center=.true.,k_all=.false.
    real(dp), allocatable :: scores_(:),pvalues_(:)
    type(feature_string),allocatable::feature_names_in_(:)
  contains
    procedure :: fit_classification=>selector_class_fit
    procedure :: fit_regression=>selector_reg_fit
    procedure,private::fit_class_csr=>selector_class_csr,fit_class_csc=>selector_class_csc
    procedure,private::fit_reg_csr=>selector_reg_csr,fit_reg_csc=>selector_reg_csc
    generic :: fit=>fit_classification,fit_regression,fit_class_csr,fit_class_csc,fit_reg_csr,fit_reg_csc
    procedure,private::fit_transform_class_dense=>selector_fit_transform_class_dense, &
      fit_transform_reg_dense=>selector_fit_transform_reg_dense,fit_transform_class_csr=>selector_fit_transform_class_csr, &
      fit_transform_class_csc=>selector_fit_transform_class_csc,fit_transform_reg_csr=>selector_fit_transform_reg_csr, &
      fit_transform_reg_csc=>selector_fit_transform_reg_csc
    generic::fit_transform=>fit_transform_class_dense,fit_transform_reg_dense,fit_transform_class_csr,fit_transform_class_csc, &
      fit_transform_reg_csr,fit_transform_reg_csc
    procedure :: fit_scores=>selector_scores_fit
    procedure :: get_support=>selector_support
    procedure :: get_support_indices=>selector_indices
    procedure,private::transform_dense=>selector_transform,transform_csr=>selector_transform_csr,transform_csc=>selector_transform_csc
    generic::transform=>transform_dense,transform_csr,transform_csc
    procedure,private::inverse_dense=>selector_inverse,inverse_csr=>selector_inverse_csr,inverse_csc=>selector_inverse_csc
    generic::inverse_transform=>inverse_dense,inverse_csr,inverse_csc
    procedure::get_feature_names_out=>selector_names
  end type
  type, extends(generic_univariate_select) :: select_percentile
  end type
  type, extends(generic_univariate_select) :: select_fpr
  end type
  type, extends(generic_univariate_select) :: select_fdr
  end type
  type, extends(generic_univariate_select) :: select_fwe
  end type
contains
  function anova_dense_sample(x) result(sample)
    real(dp), intent(in) :: x(:,:)
    type(anova_sample) :: sample
    call check_x(x)
    sample%values=x
  end function
  function anova_sparse_sample(x) result(sample)
    type(csr_matrix), intent(in) :: x
    type(anova_sample) :: sample
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'ANOVA samples must be nonempty')
    call require(all(ieee_is_finite(x%data)),'ANOVA samples must be finite')
    sample%matrix=x; sample%sparse=.true.
  end function
  function anova_two_dense(a,b) result(test)
    real(dp), intent(in) :: a(:,:),b(:,:)
    type(anova_result) :: test
    test=anova_groups([anova_sample(a),anova_sample(b)])
  end function
  function anova_two_sparse(a,b) result(test)
    type(csr_matrix), intent(in) :: a,b
    type(anova_result) :: test
    test=anova_groups([anova_sample(a),anova_sample(b)])
  end function
  recursive real(dp) function anova_numpy_sum(values) result(total)
    ! NumPy 2.2.6 loops_utils.h.src; existing NumPy BSD notice applies.
    real(dp), intent(in) :: values(:)
    real(dp) :: partial(8)
    integer :: n,i,split,whole
    n=size(values)
    if(n<8) then
      total=-0._dp
      do i=1,n
        total=total+values(i)
      end do
    else if(n<=128) then
      partial=values(:8);whole=n-mod(n,8)
      do i=9,whole,8
        partial=partial+values(i:i+7)
      end do
      total=((partial(1)+partial(2))+(partial(3)+partial(4))) &
        +((partial(5)+partial(6))+(partial(7)+partial(8)))
      do i=whole+1,n
        total=total+values(i)
      end do
    else
      split=n/2;split=split-mod(split,8)
      total=anova_numpy_sum(values(:split))+anova_numpy_sum(values(split+1:))
    end if
  end function
  function anova_groups(samples) result(test)
    type(anova_sample), intent(in) :: samples(:)
    type(anova_result) :: test
    real(dp), allocatable :: sums(:),squares(:),totals(:),all_squares(:),between(:),within(:)
    real(dp) :: msb,msw
    integer, allocatable :: counts(:)
    integer :: k,p,c,i,j,index,n
    integer(int64) :: total_count
    logical :: modes(size(ieee_all)),flags(size(ieee_all))
    k=size(samples);call require(k>0,'ANOVA requires at least one sample group')
    allocate(counts(k));p=0;total_count=0
    do c=1,k
      if(samples(c)%sparse)then
        call samples(c)%matrix%validate()
        counts(c)=samples(c)%matrix%n_rows;j=samples(c)%matrix%n_cols
        call require(all(ieee_is_finite(samples(c)%matrix%data)),'ANOVA samples must be finite')
      else
        call require(allocated(samples(c)%values),'ANOVA sample is uninitialized')
        call check_x(samples(c)%values)
        counts(c)=size(samples(c)%values,1);j=size(samples(c)%values,2)
      end if
      call require(counts(c)>0.and.j>0,'ANOVA samples must be nonempty')
      if(c==1)p=j
      call require(j==p,'ANOVA sample feature counts differ')
      total_count=total_count+counts(c)
    end do
    if(.not.samples(1)%sparse)then
      call require(.not.any(samples%sparse),'ANOVA dense-first mixed sparse samples cannot broadcast')
    end if
    call require(total_count<=int(huge(n),int64),'ANOVA sample count exceeds index capacity')
    n=int(total_count)
    allocate(sums(p),squares(p),totals(p),all_squares(p),between(p),within(p))
    allocate(test%statistic(p),test%pvalue(p))
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    totals=0;all_squares=0;between=0
    do c=1,k
      sums=0;squares=0
      if(samples(c)%sparse)then
        ! safe_sqr squares stored entries; noncanonical duplicates are retained.
        do i=1,counts(c)
          do index=samples(c)%matrix%indptr(i),samples(c)%matrix%indptr(i+1)-1
            j=samples(c)%matrix%indices(index)
            sums(j)=sums(j)+samples(c)%matrix%data(index)
            squares(j)=squares(j)+samples(c)%matrix%data(index)**2
          end do
        end do
      else if(p==1)then
        sums(1)=anova_numpy_sum(samples(c)%values(:,1))
        squares(1)=anova_numpy_sum(samples(c)%values(:,1)**2)
      else
        do i=1,counts(c)
          sums=sums+samples(c)%values(i,:)
          squares=squares+samples(c)%values(i,:)**2
        end do
      end if
      totals=totals+sums;all_squares=all_squares+squares
      between=between+sums**2/real(counts(c),dp)
    end do
    within=all_squares-totals**2/real(n,dp)
    between=between-totals**2/real(n,dp);within=within-between
    do j=1,p
      msb=between(j)/real(k-1,dp);msw=within(j)/real(n-k,dp)
      test%statistic(j)=msb/msw
      test%pvalue(j)=f_tail(test%statistic(j),k-1,n-k)
    end do
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end function
  real(dp) function beta_fraction(a,b,x) result(h)
    ! DLMF 8.17.22-23 beta fraction, evaluated by modified Lentz iteration.
    real(dp), intent(in) :: a,b,x
    real(dp), parameter :: floor_value=1.e-300_dp
    real(dp) :: c,d,delta,aa,m2
    integer :: m
    c=1; d=1-(a+b)*x/(a+1)
    if(abs(d)<floor_value) d=sign(floor_value,d)
    d=1/d; h=d
    do m=1,20000
      m2=2._dp*m; aa=m*(b-m)*x/((a-1+m2)*(a+m2))
      d=1+aa*d; c=1+aa/c
      if(abs(d)<floor_value) d=sign(floor_value,d)
      if(abs(c)<floor_value) c=sign(floor_value,c)
      d=1/d; h=h*d*c
      aa=-(a+m)*(a+b+m)*x/((a+m2)*(a+1+m2))
      d=1+aa*d; c=1+aa/c
      if(abs(d)<floor_value) d=sign(floor_value,d)
      if(abs(c)<floor_value) c=sign(floor_value,c)
      d=1/d; delta=d*c; h=h*delta
      if(abs(delta-1)<8*epsilon(1._dp)) exit
    end do
    call require(m<=20000,'univariate beta fraction failed to converge')
  end function
  real(dp) function f_tail(value,df1,df2) result(probability)
    real(dp), intent(in) :: value
    integer, intent(in) :: df1,df2
    real(dp) :: a,b,x,y,ratio,prefactor
    probability=ieee_value(0._dp,ieee_quiet_nan)
    if(ieee_is_nan(value).or.df1<=0.or.df2<=0) return
    if(value<0) return
    if(value==0) then
      probability=1; return
    end if
    if(.not.ieee_is_finite(value)) then
      probability=0; return
    end if
    a=.5_dp*df2; b=.5_dp*df1
    if(value>real(df2,dp)/df1) then
      ratio=(real(df2,dp)/df1)/value; x=ratio/(1+ratio); y=1/(1+ratio)
    else
      ratio=(real(df1,dp)/df2)*value; x=1/(1+ratio); y=ratio/(1+ratio)
    end if
    if(x==0) then
      probability=0; return
    end if
    if(y==0) then
      probability=1; return
    end if
    prefactor=exp(log_gamma(a+b)-log_gamma(a)-log_gamma(b)+a*log(x)+b*log(y))
    if(x<(a+1)/(a+b+2)) then
      probability=prefactor*beta_fraction(a,b,x)/a
    else
      probability=1-prefactor*beta_fraction(b,a,y)/b
    end if
    probability=max(0._dp,min(1._dp,probability))
  end function
  real(dp) function chi_tail(value,df) result(probability)
    ! DLMF 8.8.6 upper gamma recurrence; positive terms in log space.
    real(dp), intent(in) :: value
    integer, intent(in) :: df
    real(dp) :: x,shape
    integer :: k
    probability=ieee_value(0._dp,ieee_quiet_nan)
    if(ieee_is_nan(value).or.df<1) return
    if(value<0) return
    if(value==0) then
      probability=1; return
    end if
    if(.not.ieee_is_finite(value)) then
      probability=0; return
    end if
    x=.5_dp*value; probability=0
    if(mod(df,2)==1) then
      probability=erfc(sqrt(x))
      do k=0,df/2-1
        shape=k+.5_dp
        probability=probability+exp(shape*log(x)-x-log_gamma(shape+1))
      end do
    else
      do k=0,df/2-1
        probability=probability+exp(real(k,dp)*log(x)-x-log_gamma(real(k+1,dp)))
      end do
    end if
    probability=max(0._dp,min(1._dp,probability))
  end function

  subroutine classification_scores_dense(x,y,scores,pvalues,score_func)
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    real(dp),allocatable,intent(out)::scores(:),pvalues(:)
    character(*),optional,intent(in)::score_func
    integer,allocatable::classes(:),counts(:)
    real(dp),allocatable::sums(:,:),squares(:,:),terms(:)
    type(ieee_status_type)::status
    character(16)::kind
    integer::i,j,c,k,p,n,t
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    kind='f_classif';if(present(score_func))kind=score_func
    call require(kind=='f_classif'.or.kind=='chi2','unknown univariate classification score')
    call check_xy(x,size(y));call classification_partition(y,classes,counts)
    p=size(x,2);n=size(x,1);k=size(counts)
    if(kind=='chi2')then
      call classification_dense_chi2(x,classes,counts,scores,pvalues)
    else
      allocate(sums(p,k),squares(p,k));sums=0;squares=0
      if(p==1)then
        do c=1,k
          allocate(terms(counts(c)));t=0
          do i=1,n
            if(classes(i)/=c)cycle
            t=t+1;terms(t)=x(i,1)
          end do
          sums(1,c)=ieee_difference(0._dp,-anova_numpy_sum(terms))
          do i=1,size(terms);terms(i)=ieee_product(terms(i),terms(i));end do
          squares(1,c)=ieee_difference(0._dp,-anova_numpy_sum(terms));deallocate(terms)
        end do
      else
        ! Source boolean row selection creates C-contiguous class groups.
        do i=1,n
          c=classes(i)
          do j=1,p
            sums(j,c)=ieee_difference(sums(j,c),-x(i,j))
            squares(j,c)=ieee_difference(squares(j,c),-ieee_product(x(i,j),x(i,j)))
          end do
        end do
      end if
      call classification_anova(sums,squares,counts,scores,pvalues)
      do j=1,p;pvalues(j)=classification_dense_tail(scores(j),k-1,n-k);end do
    end if
    call ieee_set_status(status)
  end subroutine

  subroutine regression_scores_dense(x,y,scores,pvalues,center)
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), allocatable, intent(out) :: scores(:),pvalues(:)
    logical, optional, intent(in) :: center
    real(dp) :: target(size(y)),norm_x,norm_y,r,r2,mean
    logical :: centered
    integer :: j,n,df
    call check_xy(x,size(y)); call check_x(reshape(y,[size(y),1]))
    centered=.true.; if(present(center)) centered=center
    n=size(y); df=n-merge(2,1,centered)
    call require(df>0,'univariate regression requires positive residual degrees of freedom')
    allocate(scores(size(x,2)),pvalues(size(x,2))); target=y
    if(centered) target=y-sum(y)/real(n,dp)
    norm_y=sqrt(sum(target**2))
    do j=1,size(x,2)
      mean=0; if(centered) mean=sum(x(:,j))/real(n,dp)
      norm_x=sqrt(max(0._dp,sum(x(:,j)**2)-real(n,dp)*mean**2))
      if(norm_x==0.or.norm_y==0) then
        scores(j)=0; pvalues(j)=1; cycle
      end if
      r=dot_product(target,x(:,j))/norm_x/norm_y; r2=r*r
      if(r2==1) then
        scores(j)=huge(1._dp); pvalues(j)=0
      else
        scores(j)=r2/(1-r2)*df
        if(scores(j)<0) then
          ! stats.f.sf returns one below support; ANOVA uses special.fdtrc.
          pvalues(j)=1
        else
          pvalues(j)=f_tail(scores(j),1,df)
        end if
      end if
    end do
  end subroutine

  subroutine selector_class_fit(self,x,y,score_func,feature_names)
    class(generic_univariate_select), intent(inout) :: self
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    character(*), optional, intent(in) :: score_func
    real(dp), allocatable :: scores(:),pvalues(:)
    character(16) :: kind
    kind=self%score_func; if(kind=='auto') kind='f_classif'
    if(present(score_func)) kind=score_func
    call univariate_classification_scores(x,y,scores,pvalues,kind)
    call self%fit_scores(scores,pvalues,feature_names)
  end subroutine
  subroutine selector_reg_fit(self,x,y,feature_names)
    class(generic_univariate_select), intent(inout) :: self
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp), intent(in) :: x(:,:),y(:)
    real(dp), allocatable :: scores(:),pvalues(:)
    call require(self%score_func=='auto'.or.self%score_func=='f_regression','unknown univariate regression score')
    call univariate_regression_scores(x,y,scores,pvalues,self%center)
    call self%fit_scores(scores,pvalues,feature_names)
  end subroutine
  subroutine selector_scores_fit(self,scores,pvalues,feature_names)
    class(generic_univariate_select), intent(inout) :: self
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp), intent(in) :: scores(:)
    real(dp), optional, intent(in) :: pvalues(:)
    logical, allocatable :: mask(:)
    integer::j
    call require(size(scores)>0,'univariate scores must be nonempty')
    self%scores_=scores; self%n_features_in_=size(scores)
    if(allocated(self%pvalues_)) deallocate(self%pvalues_)
    if(present(pvalues)) then
      call require(size(pvalues)==size(scores),'univariate p-value count mismatch')
      self%pvalues_=pvalues
    end if
    if(allocated(self%feature_names_in_))deallocate(self%feature_names_in_)
    if(present(feature_names))then
      call require(size(feature_names)==size(scores),'univariate feature name count mismatch')
      do j=1,size(feature_names)
        call require(allocated(feature_names(j)%text),'univariate feature name is unallocated')
      end do
      self%feature_names_in_=feature_names
    end if
    mask=self%get_support()
  end subroutine
  subroutine selection_control(self,kind,value)
    class(generic_univariate_select), intent(in) :: self
    character(*), intent(out) :: kind
    real(dp), intent(out) :: value
    select type(self)
    type is(select_percentile); kind='percentile'; value=self%percentile
    type is(select_fpr); kind='fpr'; value=self%alpha
    type is(select_fdr); kind='fdr'; value=self%alpha
    type is(select_fwe); kind='fwe'; value=self%alpha
    class default; kind=self%mode; value=self%param
    end select
    if(kind=='k_best'.and.self%k_all) value=real(self%n_features_in_,dp)
    call require(ieee_is_finite(value),'univariate selection parameter must be finite')
    select case(trim(kind))
    case('percentile'); call require(value>=0.and.value<=100,'univariate percentile must be in [0,100]')
    case('fpr','fdr','fwe'); call require(value>=0.and.value<=1,'univariate alpha must be in [0,1]')
    case('k_best')
      call require(value>=0.and.value<=real(huge(1),dp),'univariate k must be a nonnegative supported integer')
      call require(value==aint(value),'univariate k must be integral')
    case default; call require(.false.,'unknown univariate selection mode')
    end select
  end subroutine
  function selector_support(self) result(mask)
    class(generic_univariate_select), intent(in) :: self
    logical, allocatable :: mask(:)
    real(dp), allocatable :: clean(:)
    integer, allocatable :: order(:),ties(:),ids(:)
    real(dp) :: value,threshold,position,fraction,lower,upper
    character(16) :: kind
    integer :: p,j,left,right,keep
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%scores_),'univariate selector is not fitted')
    call selection_control(self,kind,value); p=size(self%scores_); allocate(mask(p)); mask=.false.
    if(kind=='percentile'.or.kind=='k_best') then
      clean=self%scores_
      do j=1,p
        if(ieee_is_nan(clean(j))) clean(j)=-huge(1._dp)
      end do
      order=argsort(clean)
      if(kind=='k_best') then
        keep=min(p,int(value)); if(keep>0) mask(order(p-keep+1:))=.true.
      else if(value==100) then
        mask=.true.
      else if(value/=0) then
        position=real(p-1,dp)*((100-value)/100); left=int(floor(position))+1; right=min(p,left+1)
        fraction=position-floor(position); lower=clean(order(left)); upper=clean(order(right))
        ! NumPy 2.2.6 _function_base_impl._lerp: subtract, multiply, add;
        ! then use the upper endpoint when the fraction is at least one half.
        threshold=ieee_difference(upper,lower)
        if(fraction<.5_dp)then
          threshold=ieee_difference(lower,-ieee_product(threshold,fraction))
        else
          threshold=ieee_difference(upper,ieee_product(threshold,ieee_difference(1._dp,fraction)))
        end if
        if(.not.ieee_is_nan(threshold)) then
          mask=clean>threshold; ids=[(j,j=1,p)]; ties=pack(ids,clean==threshold)
          keep=int(real(p,dp)*value/100)-count(mask)
          if(keep<0) keep=size(ties)+keep
          keep=max(0,min(size(ties),keep)); mask(ties(:keep))=.true.
        end if
      end if
    else
      call require(allocated(self%pvalues_),'univariate selection mode requires p-values')
      select case(kind)
      case('fpr','fwe')
        threshold=value; if(kind=='fwe') threshold=value/p
        do j=1,p
          if(ieee_is_nan(self%pvalues_(j))) cycle
          mask(j)=self%pvalues_(j)<threshold
        end do
      case('fdr')
        clean=self%pvalues_
        do j=1,p
          if(ieee_is_nan(clean(j))) clean(j)=ieee_value(0._dp,ieee_positive_inf)
        end do
        order=argsort(clean); threshold=-huge(1._dp)
        do j=1,p
          if(clean(order(j))<=value/real(p,dp)*j) threshold=clean(order(j))
        end do
        do j=1,p
          if(ieee_is_nan(self%pvalues_(j))) cycle
          mask(j)=self%pvalues_(j)<=threshold
        end do
      end select
    end if
    call ieee_set_status(status)
  end function
  function selector_indices(self) result(indices)
    class(generic_univariate_select), intent(in) :: self
    integer, allocatable :: indices(:),ids(:)
    logical, allocatable :: mask(:)
    integer :: j
    mask=self%get_support(); ids=[(j,j=1,size(mask))]; indices=pack(ids,mask)
  end function
  function selector_transform(self,x) result(z)
    class(generic_univariate_select), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    integer, allocatable :: indices(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    indices=self%get_support_indices(); call check_x(x)
    call require(size(x,2)==self%n_features_in_,'univariate transform feature count mismatch')
    z=x(:,indices)
    call ieee_set_status(status)
  end function
  function selector_inverse(self,x) result(z)
    class(generic_univariate_select), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    integer, allocatable :: indices(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    indices=self%get_support_indices()
    call require(size(x,1)>0,'univariate inverse requires nonempty rows')
    call require(all(ieee_is_finite(x)),'univariate inverse contains nonfinite values')
    call require(size(x,2)==size(indices),'univariate inverse feature count mismatch')
    allocate(z(size(x,1),self%n_features_in_)); z=0; z(:,indices)=x
    call ieee_set_status(status)
  end function
  function selector_names(self,input_features)result(names)
    class(generic_univariate_select),intent(in)::self
    type(feature_string),optional,intent(in)::input_features(:)
    type(feature_string),allocatable::names(:),all_names(:)
    integer,allocatable::indices(:)
    integer::j
    character(32)::text
    indices=self%get_support_indices()
    if(present(input_features))then
      call require(size(input_features)==self%n_features_in_,'univariate selector feature name count mismatch')
      all_names=input_features
      do j=1,size(all_names)
        call require(allocated(all_names(j)%text),'univariate selector feature name is unallocated')
        if(allocated(self%feature_names_in_))call require(all_names(j)%text==self%feature_names_in_(j)%text, &
          'univariate selector feature names differ')
      end do
    else if(allocated(self%feature_names_in_))then
      all_names=self%feature_names_in_
    else
      allocate(all_names(self%n_features_in_))
      do j=1,size(all_names);write(text,'(a,i0)')'x',j-1;all_names(j)%text=trim(text);end do
    end if
    names=all_names(indices)
  end function
  function selector_transform_csr(self,x)result(z)
    class(generic_univariate_select),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z,work
    logical,allocatable::mask(:)
    integer,allocatable::mapping(:)
    type(ieee_status_type)::status
    integer::i,k,n,j
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
    call require(all(ieee_is_finite(x%data)),'univariate transform contains nonfinite values')
    mask=self%get_support();work=csr_active_prefix(x)
    call require(work%n_rows>0.and.work%n_cols>0,'univariate selector X must be nonempty')
    call require(work%n_cols==size(mask),'univariate selector feature count mismatch')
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
  function selector_transform_csc(self,x)result(z)
    class(generic_univariate_select),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::z,rows
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    rows=csr_from_csc(x);z=selector_transform_csr(self,rows)
    call ieee_set_status(status)
  end function
  function selector_inverse_csc(self,x)result(z)
    class(generic_univariate_select),intent(in)::self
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
  function selector_inverse_csr(self,x)result(z)
    class(generic_univariate_select),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csc_matrix)::z,columns
    type(csr_matrix)::work
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    work=csr_active_prefix(x);columns=csc_from_csr(work);z=selector_inverse_csc(self,columns)
    call ieee_set_status(status)
  end function
  subroutine classification_partition(y,classes,counts)
    integer,intent(in)::y(:)
    integer,allocatable,intent(out)::classes(:),counts(:)
    integer,allocatable::order(:),work(:)
    integer::i,k,last
    call require(size(y)>0,'classification labels must be nonempty')
    order=numpy_argsort(real(y,dp));allocate(classes(size(y)),work(size(y)));work=0;k=0;last=0
    do i=1,size(y)
      if(i==1)then
        k=k+1
      else if(y(order(i))/=last)then
        k=k+1
      end if
      last=y(order(i));classes(order(i))=k;work(k)=work(k)+1
    end do
    counts=work(:k)
  end subroutine
  subroutine classification_csr_check(x,y)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    call validate_compressed_storage(x%n_rows,x%n_cols,x%indptr,x%indices,x%data)
    call require(x%n_rows>0.and.x%n_cols>0,'classification X must be nonempty')
    call require(x%n_rows==size(y),'classification label count mismatch')
    call require(all(ieee_is_finite(x%data)),'classification X contains nonfinite values')
  end subroutine
  subroutine classification_anova(sums,squares,counts,scores,pvalues)
    real(dp),intent(in)::sums(:,:),squares(:,:)
    integer,intent(in)::counts(:)
    real(dp),allocatable,intent(out)::scores(:),pvalues(:)
    real(dp),allocatable::total(:),square(:),between(:),within(:)
    real(dp)::correction,msb,msw
    integer::c,j,n,k,p
    p=size(sums,1);k=size(counts);n=sum(counts)
    allocate(total(p),square(p),between(p),within(p),scores(p),pvalues(p));total=0;square=0;between=0
    do c=1,k
      do j=1,p
        total(j)=ieee_difference(total(j),-sums(j,c));square(j)=ieee_difference(square(j),-squares(j,c))
        between(j)=ieee_difference(between(j),-ieee_quotient(ieee_product(sums(j,c),sums(j,c)),real(counts(c),dp)))
      end do
    end do
    do j=1,p
      correction=ieee_quotient(ieee_product(total(j),total(j)),real(n,dp))
      within(j)=ieee_difference(square(j),correction);between(j)=ieee_difference(between(j),correction)
      within(j)=ieee_difference(within(j),between(j))
      msb=ieee_quotient(between(j),real(k-1,dp));msw=ieee_quotient(within(j),real(n-k,dp))
      scores(j)=ieee_quotient(msb,msw);pvalues(j)=f_tail(scores(j),k-1,n-k)
    end do
  end subroutine
  real(dp) function classification_reduceat(values)result(value)
    real(dp),intent(in)::values(:)
    value=values(1)
    if(size(values)>1)value=ieee_difference(value,-anova_numpy_sum(values(2:)))
  end function
  subroutine classification_chi2(x,classes,counts,scores,pvalues)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::classes(:),counts(:)
    real(dp),allocatable,intent(out)::scores(:),pvalues(:)
    real(dp),allocatable::observed(:,:),total(:),probability(:),terms(:)
    real(dp)::expected,difference,fraction
    integer::k,p,i,j,t,c
    k=size(counts);p=x%n_cols
    call require(all(x%data>=0),'univariate chi2 requires nonnegative X')
    allocate(scores(p),pvalues(p));scores=ieee_value(0._dp,ieee_quiet_nan);pvalues=scores
    ! LabelBinarizer's single-column result expands to two classes even when
    ! there is only one observed label; the zero-probability head yields NaNs.
    if(k==1)return
    allocate(observed(p,k),total(p),probability(k),terms(k));observed=0;total=0;probability=0
    fraction=ieee_quotient(1._dp,real(x%n_rows,dp))
    if(k==2)then
      probability=real(counts,dp)/real(x%n_rows,dp)
    else
      ! Sparse Y.mean(axis=0) scales each stored one before summing.
      do i=1,x%n_rows
        c=classes(i);probability(c)=ieee_difference(probability(c),-fraction)
      end do
    end if
    do i=1,x%n_rows
      c=classes(i)
      do t=x%indptr(i),x%indptr(i+1)-1
        j=x%indices(t);observed(j,c)=ieee_difference(observed(j,c),-x%data(t))
        total(j)=ieee_difference(total(j),-x%data(t))
      end do
    end do
    do j=1,p
      do c=1,k
        expected=ieee_product(probability(c),total(j));difference=ieee_difference(observed(j,c),expected)
        terms(c)=ieee_quotient(ieee_product(difference,difference),expected)
      end do
      ! Both dense binary Y.T@X and sparse multiclass CSC products yield
      ! Fortran-contiguous observed arrays; NumPy reduces classes pairwise.
      scores(j)=ieee_difference(0._dp,-anova_numpy_sum(terms))
      pvalues(j)=chi_tail(scores(j),k-1)
    end do
  end subroutine
  subroutine classification_scores_csr(x,y,scores,pvalues,score_func)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),allocatable,intent(out)::scores(:),pvalues(:)
    character(*),optional,intent(in)::score_func
    character(16)::kind
    integer,allocatable::classes(:),counts(:)
    real(dp),allocatable::sums(:,:),squares(:,:)
    type(csr_matrix)::work
    type(ieee_status_type)::status
    integer::i,j,t,c
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call classification_csr_check(x,y);kind='f_classif';if(present(score_func))kind=score_func
    call require(kind=='f_classif'.or.kind=='chi2','unknown univariate classification score')
    call classification_partition(y,classes,counts);work=csr_active_prefix(x)
    if(kind=='chi2')then
      ! Check the full allocated CSR buffer, including inactive capacity.
      call require(all(x%data>=0),'univariate chi2 requires nonnegative X')
      call classification_chi2(work,classes,counts,scores,pvalues)
    else
      allocate(sums(x%n_cols,size(counts)),squares(x%n_cols,size(counts)));sums=0;squares=0
      do i=1,x%n_rows
        c=classes(i)
        do t=work%indptr(i),work%indptr(i+1)-1
          j=work%indices(t);sums(j,c)=ieee_difference(sums(j,c),-work%data(t))
          squares(j,c)=ieee_difference(squares(j,c),-ieee_product(work%data(t),work%data(t)))
        end do
      end do
      call classification_anova(sums,squares,counts,scores,pvalues)
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine classification_scores_csc(x,y,scores,pvalues,score_func)
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    real(dp),allocatable,intent(out)::scores(:),pvalues(:)
    character(*),optional,intent(in)::score_func
    character(16)::kind
    integer,allocatable::classes(:),counts(:),length(:),offset(:),cursor(:)
    real(dp),allocatable::sums(:,:),squares(:,:),values(:)
    type(csr_matrix)::rows
    type(ieee_status_type)::status
    integer::j,t,c,k,n,first,last
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    kind='f_classif';if(present(score_func))kind=score_func
    call require(kind=='f_classif'.or.kind=='chi2','unknown univariate classification score')
    if(kind=='chi2')then
      ! Source chi2 converts CSC to CSR before finite/nonnegative checking.
      rows=csr_from_csc(x);call classification_scores_csr(rows,y,scores,pvalues,kind)
    else
      call x%validate();call require(x%n_rows>0.and.x%n_cols>0,'classification X must be nonempty')
      call require(x%n_rows==size(y),'classification label count mismatch')
      call require(all(ieee_is_finite(x%data)),'classification X contains nonfinite values')
      call classification_partition(y,classes,counts);k=size(counts)
      allocate(sums(x%n_cols,k),squares(x%n_cols,k),length(k),offset(k+1),cursor(k));sums=0;squares=0
      do j=1,x%n_cols
        length=0
        do t=x%indptr(j),x%indptr(j+1)-1;c=classes(x%indices(t));length(c)=length(c)+1;end do
        offset(1)=1
        do c=1,k;offset(c+1)=offset(c)+length(c);end do
        n=offset(k+1)-1;allocate(values(n));cursor=offset(:k)
        do t=x%indptr(j),x%indptr(j+1)-1
          c=classes(x%indices(t));values(cursor(c))=x%data(t);cursor(c)=cursor(c)+1
        end do
        do c=1,k
          first=offset(c);last=offset(c+1)-1
          if(last<first)cycle
          sums(j,c)=classification_reduceat(values(first:last))
          values(first:last)=values(first:last)**2
          squares(j,c)=classification_reduceat(values(first:last))
        end do
        deallocate(values)
      end do
      call classification_anova(sums,squares,counts,scores,pvalues)
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine selector_class_csr(self,x,y,score_func,feature_names)
    class(generic_univariate_select),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    character(*),optional,intent(in)::score_func
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::scores(:),pvalues(:)
    character(16)::kind
    kind=self%score_func;if(kind=='auto')kind='f_classif'
    if(present(score_func))kind=score_func
    call univariate_classification_scores(x,y,scores,pvalues,kind);call self%fit_scores(scores,pvalues,feature_names)
  end subroutine
  subroutine selector_class_csc(self,x,y,score_func,feature_names)
    class(generic_univariate_select),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    character(*),optional,intent(in)::score_func
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::scores(:),pvalues(:)
    type(ieee_status_type)::status
    character(16)::kind
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call x%validate();call require(all(ieee_is_finite(x%data)),'classification X contains nonfinite values')
    kind=self%score_func;if(kind=='auto')kind='f_classif'
    if(present(score_func))kind=score_func
    call univariate_classification_scores(x,y,scores,pvalues,kind);call self%fit_scores(scores,pvalues,feature_names)
    call ieee_set_status(status)
  end subroutine
  function selector_fit_transform_class_dense(self,x,y,score_func,feature_names)result(z)
    class(generic_univariate_select),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::y(:)
    character(*),optional,intent(in)::score_func
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::z(:,:)
    call self%fit(x,y,score_func,feature_names);z=self%transform(x)
  end function
  function selector_fit_transform_reg_dense(self,x,y,feature_names)result(z)
    class(generic_univariate_select),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),intent(in)::y(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::z(:,:)
    call self%fit(x,y,feature_names);z=self%transform(x)
  end function
  function selector_fit_transform_class_csr(self,x,y,score_func,feature_names)result(z)
    class(generic_univariate_select),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,intent(in)::y(:)
    character(*),optional,intent(in)::score_func
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,y,score_func,feature_names);z=self%transform(x)
  end function
  function selector_fit_transform_class_csc(self,x,y,score_func,feature_names)result(z)
    class(generic_univariate_select),intent(inout)::self
    type(csc_matrix),intent(in)::x
    integer,intent(in)::y(:)
    character(*),optional,intent(in)::score_func
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,y,score_func,feature_names);z=self%transform(x)
  end function
  subroutine regression_f_scores(correlation,n,center,force_finite,scores,pvalues)
    real(dp),intent(in)::correlation(:)
    integer,intent(in)::n
    logical,intent(in)::center,force_finite
    real(dp),allocatable,intent(out)::scores(:),pvalues(:)
    real(dp)::square
    integer::df,j
    df=n-merge(2,1,center);allocate(scores(size(correlation)),pvalues(size(correlation)))
    pvalues=ieee_value(0._dp,ieee_quiet_nan)
    do j=1,size(correlation)
      square=ieee_product(correlation(j),correlation(j))
      scores(j)=ieee_product(ieee_quotient(square,ieee_difference(1._dp,square)),real(df,dp))
      ! stats.f.sf checks distribution parameters first and returns one below
      ! support; f_tail represents the different ANOVA fdtrc contract.
      if(df>0)then
        if(scores(j)<0)then
          pvalues(j)=1
        else
          pvalues(j)=regression_tail(scores(j),df)
        end if
      end if
      if(force_finite)then
        if(ieee_is_nan(scores(j)))then
          scores(j)=0;pvalues(j)=1
        else if(.not.ieee_is_finite(scores(j)))then
          scores(j)=huge(1._dp)
        end if
      end if
    end do
  end subroutine
  subroutine regression_scores_csr(x,y,scores,pvalues,center,force_finite)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),allocatable,intent(out)::scores(:),pvalues(:)
    logical,optional,intent(in)::center,force_finite
    real(dp),allocatable::correlation(:)
    type(ieee_status_type)::status
    logical::centered,finite
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    centered=.true.;finite=.true.;if(present(center))centered=center;if(present(force_finite))finite=force_finite
    correlation=r_regression(x,y,centered,finite)
    call regression_f_scores(correlation,size(y),centered,finite,scores,pvalues)
    call ieee_set_status(status)
  end subroutine
  subroutine selector_reg_csr(self,x,y,feature_names)
    class(generic_univariate_select),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::scores(:),pvalues(:)
    call require(self%score_func=='auto'.or.self%score_func=='f_regression','unknown univariate regression score')
    call univariate_regression_scores(x,y,scores,pvalues,self%center)
    call self%fit_scores(scores,pvalues,feature_names)
  end subroutine
  function selector_fit_transform_reg_csr(self,x,y,feature_names)result(z)
    class(generic_univariate_select),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,y,feature_names);z=self%transform(x)
  end function
  subroutine regression_scores_csc(x,y,scores,pvalues,center,force_finite)
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    real(dp),allocatable,intent(out)::scores(:),pvalues(:)
    logical,optional,intent(in)::center,force_finite
    real(dp),allocatable::correlation(:)
    type(ieee_status_type)::status
    logical::centered,finite
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    centered=.true.;finite=.true.;if(present(center))centered=center;if(present(force_finite))finite=force_finite
    correlation=r_regression(x,y,centered,finite)
    call regression_f_scores(correlation,size(y),centered,finite,scores,pvalues)
    call ieee_set_status(status)
  end subroutine
  subroutine selector_reg_csc(self,x,y,feature_names)
    class(generic_univariate_select),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::scores(:),pvalues(:)
    call require(self%score_func=='auto'.or.self%score_func=='f_regression','unknown univariate regression score')
    call univariate_regression_scores(x,y,scores,pvalues,self%center)
    call self%fit_scores(scores,pvalues,feature_names)
  end subroutine
  function selector_fit_transform_reg_csc(self,x,y,feature_names)result(z)
    class(generic_univariate_select),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),intent(in)::y(:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix)::z
    call self%fit(x,y,feature_names);z=self%transform(x)
  end function
  real(dp) function regression_tail(value,df)result(probability)
    ! SciPy 1.15.3 fdtrc: I_[df/(df+F)](df/2,1/2).
    ! Match the rounded argument and its 1-x complement before evaluating
    ! the retained native incomplete-beta approximation. In particular a tiny
    ! positive F can round the beta argument to exactly one.
    real(dp),intent(in)::value
    integer,intent(in)::df
    real(dp)::a,b,x,y,prefactor
    probability=ieee_value(0._dp,ieee_quiet_nan)
    if(df<=0.or.ieee_is_nan(value))return
    if(value<0)then
      probability=1;return
    end if
    x=ieee_quotient(real(df,dp),ieee_difference(real(df,dp),-value))
    if(x==1)then
      probability=1;return
    else if(x==0)then
      probability=0;return
    end if
    a=.5_dp*df;b=.5_dp;y=ieee_difference(1._dp,x)
    prefactor=exp(log_gamma(a+b)-log_gamma(a)-log_gamma(b)+a*log(x)+b*log(y))
    if(x<(a+1)/(a+b+2))then
      probability=prefactor*beta_fraction(a,b,x)/a
    else
      probability=1-prefactor*beta_fraction(b,a,y)/b
    end if
    probability=max(0._dp,min(1._dp,probability))
  end function
  subroutine classification_dense_chi2(x,classes,counts,scores,pvalues)
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::classes(:),counts(:)
    real(dp),allocatable,intent(out)::scores(:),pvalues(:)
    real(dp),allocatable::observed(:,:),total(:),probability(:),terms(:)
    real(dp)::expected,difference,fraction
    integer::k,p,n,i,j,c
    n=size(x,1);p=size(x,2);k=size(counts)
    call require(all(x>=0),'univariate chi2 requires nonnegative X')
    allocate(scores(p),pvalues(p));scores=ieee_value(0._dp,ieee_quiet_nan);pvalues=scores
    if(k==1)return
    allocate(observed(p,k),total(p),probability(k),terms(k));observed=0;total=0;probability=0
    fraction=ieee_quotient(1._dp,real(n,dp))
    if(k==2)then
      probability=real(counts,dp)/real(n,dp)
    else
      do i=1,n
        c=classes(i);probability(c)=ieee_difference(probability(c),-fraction)
      end do
    end if
    do i=1,n
      c=classes(i)
      do j=1,p
        observed(j,c)=ieee_difference(observed(j,c),-x(i,j))
        total(j)=ieee_difference(total(j),-x(i,j))
      end do
    end do
    if(p==1)total(1)=ieee_difference(0._dp,-anova_numpy_sum(x(:,1)))
    if(k==2)call classification_binary_observed(x,classes,observed)
    do j=1,p
      do c=1,k
        expected=ieee_product(probability(c),total(j));difference=ieee_difference(observed(j,c),expected)
        terms(c)=ieee_quotient(ieee_product(difference,difference),expected)
      end do
      scores(j)=0
      if(p==1)then
        scores(j)=ieee_difference(scores(j),-anova_numpy_sum(terms))
      else
        ! Dense observed arrays are C-contiguous; reduce classes serially.
        do c=1,k;scores(j)=ieee_difference(scores(j),-terms(c));end do
      end if
      pvalues(j)=chi_tail(scores(j),k-1)
    end do
  end subroutine
  real(dp) function classification_dense_tail(value,df1,df2)result(probability)
    ! Pinned SciPy fdtrc beta argument: df2/(df2+df1*F).
    real(dp),intent(in)::value
    integer,intent(in)::df1,df2
    real(dp)::a,b,x,y,prefactor
    probability=ieee_value(0._dp,ieee_quiet_nan)
    if(df1<=0.or.df2<=0.or.ieee_is_nan(value))return
    if(value<0)return
    x=ieee_quotient(real(df2,dp),ieee_difference(real(df2,dp),-ieee_product(real(df1,dp),value)))
    if(x==1)then
      probability=1;return
    else if(x==0)then
      probability=0;return
    end if
    a=.5_dp*df2;b=.5_dp*df1;y=ieee_difference(1._dp,x)
    prefactor=exp(log_gamma(a+b)-log_gamma(a)-log_gamma(b)+a*log(x)+b*log(y))
    if(x<(a+1)/(a+b+2))then
      probability=prefactor*beta_fraction(a,b,x)/a
    else
      probability=1-prefactor*beta_fraction(b,a,y)/b
    end if
    probability=max(0._dp,min(1._dp,probability))
  end function
  subroutine classification_binary_observed(x,classes,observed)
    ! Scalar OpenBLAS 0.3.29 SkylakeX NN small-GEMM remainder protocol.
    ! Copyright (c) 2021 The OpenBLAS Project; retained BSD license/notices.
    ! NumPy casts the binary integer label matrix to a C-contiguous double
    ! operand. Its small GEMM uses eight K lanes on up to four leftover rows
    ! when K>=16; larger remainders or shorter K use serial feature lanes.
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::classes(:)
    real(dp),intent(inout)::observed(:,:)
    real(dp)::lane(8),v(4),left,right
    integer::p,n,rem,first,j,c,i,index
    p=size(x,2);n=size(x,1);rem=modulo(p,8);first=p-rem+1
    if(p<=1.or.rem==0.or.rem>4.or.n<16)return
    if(real(p,dp)*2*real(n,dp)>1.e6_dp)return
    do j=first,p
      do c=1,2
        lane=0
        do i=1,n
          if(classes(i)/=c)cycle
          index=modulo(i-1,8)+1;lane(index)=ieee_difference(lane(index),-x(i,j))
        end do
        if(rem>=4.and.j<first+4)then
          left=ieee_difference(ieee_difference(lane(1),-lane(2)),-ieee_difference(lane(3),-lane(4)))
          right=ieee_difference(ieee_difference(lane(5),-lane(6)),-ieee_difference(lane(7),-lane(8)))
          observed(j,c)=ieee_difference(left,-right)
        else
          do i=1,4;v(i)=ieee_difference(lane(i),-lane(i+4));end do
          observed(j,c)=ieee_difference(ieee_difference(v(1),-v(3)),-ieee_difference(v(2),-v(4)))
        end if
      end do
    end do
  end subroutine
end module
