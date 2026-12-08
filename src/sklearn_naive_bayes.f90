! Gaussian streaming/weighted updates follow sklearn 1.6.1 naive_bayes.py.
! BSD attribution: THIRD_PARTY_NOTICES.md and LICENSES/scikit-learn-COPYING.
module sklearn_naive_bayes
  use sklearn_nb_normalization,only:nb_logsumexp
  use sklearn_categorical_nb, only: categorical_nb,categorical_table
  use sklearn_common
  use sklearn_sparse, only: csr_matrix
  use sklearn_ieee_math, only: ieee_difference,ieee_product,ieee_quotient
  use sklearn_kernel_dispatch,only:kernel_blas_inner_product
  use sklearn_metrics, only: accuracy_score
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan, &
    ieee_negative_inf,ieee_positive_inf,ieee_fma
  implicit none
  private
  public :: categorical_nb,categorical_table
  public :: gaussian_nb, multinomial_nb, bernoulli_nb, complement_nb
  type :: gaussian_nb
    real(dp) :: var_smoothing=1.e-9_dp,epsilon_=0
    integer, allocatable :: classes_(:)
    real(dp), allocatable :: theta_(:,:),var_(:,:),class_prior_(:),class_count_(:)
    integer :: n_features_in_=0
    real(dp), allocatable :: priors(:)
  contains
    procedure :: fit=>gaussian_fit
    procedure :: partial_fit=>gaussian_partial_fit
    procedure :: joint_log_likelihood=>gaussian_joint
    procedure :: predict_joint_log_proba=>gaussian_joint
    procedure :: predict_log_proba=>gaussian_log_proba
    procedure :: predict_proba=>gaussian_proba
    procedure :: predict=>gaussian_predict
    procedure :: score=>gaussian_score
  end type
  type :: multinomial_nb
    real(dp) :: alpha=1
    logical :: fit_prior=.true.,force_alpha=.true.
    real(dp), allocatable :: alpha_per_feature(:)
    integer :: n_features_in_=0
    real(dp), allocatable :: class_prior(:),feature_count_(:,:)
    integer, allocatable :: classes_(:)
    real(dp), allocatable :: feature_log_prob_(:,:),class_log_prior_(:),class_count_(:)
  contains
    procedure, private :: fit_dense=>multinomial_fit,fit_sparse=>discrete_fit_sparse
    generic :: fit=>fit_dense,fit_sparse
    procedure, private :: partial_fit_dense=>discrete_partial_fit,partial_fit_sparse=>discrete_partial_fit_sparse
    generic :: partial_fit=>partial_fit_dense,partial_fit_sparse
    procedure, private :: joint_dense=>multinomial_joint,joint_sparse=>multinomial_joint_sparse
    generic :: joint_log_likelihood=>joint_dense,joint_sparse
    procedure, private :: log_proba_dense=>discrete_log_proba,log_proba_sparse=>discrete_log_proba_sparse
    generic :: predict_log_proba=>log_proba_dense,log_proba_sparse
    procedure, private :: proba_dense=>discrete_proba,proba_sparse=>discrete_proba_sparse
    generic :: predict_proba=>proba_dense,proba_sparse
    procedure, private :: predict_dense=>discrete_predict,predict_sparse=>discrete_predict_sparse
    generic :: predict=>predict_dense,predict_sparse
    procedure, private :: score_dense=>discrete_score,score_sparse=>discrete_score_sparse
    generic :: score=>score_dense,score_sparse
  end type
  type, extends(multinomial_nb) :: bernoulli_nb
    real(dp) :: binarize_threshold=0
    logical :: binarize=.true.
  contains
    procedure, private :: fit_dense=>bernoulli_fit
    procedure, private :: joint_dense=>bernoulli_joint,joint_sparse=>bernoulli_joint_sparse
  end type
  type, extends(multinomial_nb) :: complement_nb
    logical :: norm=.false.
    real(dp), allocatable :: feature_all_(:)
  contains
    procedure, private :: fit_dense=>complement_fit
    procedure, private :: joint_dense=>complement_joint,joint_sparse=>complement_joint_sparse
  end type
contains
  impure elemental real(dp)function gaussian_add(a,b)result(value)
    real(dp),intent(in)::a,b
    value=ieee_difference(a,-b)
  end function
  impure elemental real(dp)function gaussian_subtract(a,b)result(value)
    real(dp),intent(in)::a,b
    value=ieee_difference(a,b)
  end function
  impure elemental real(dp)function gaussian_multiply(a,b)result(value)
    real(dp),intent(in)::a,b
    value=ieee_product(a,b)
  end function
  impure elemental real(dp)function gaussian_divide(a,b)result(value)
    real(dp),intent(in)::a,b
    value=ieee_quotient(a,b)
  end function
  recursive real(dp)function gaussian_sum(values)result(total)
    real(dp),intent(in)::values(:)
    real(dp)::partial(8),left,right
    integer::n,i,j,whole,split
    n=size(values);total=-0._dp
    if(n<8)then
      do i=1,n
        total=gaussian_add(total,values(i))
      end do
    else if(n<=128)then
      partial=values(:8);whole=n-mod(n,8)
      do i=9,whole,8
        do j=1,8
          partial(j)=gaussian_add(partial(j),values(i+j-1))
        end do
      end do
      left=gaussian_add(gaussian_add(partial(1),partial(2)),gaussian_add(partial(3),partial(4)))
      right=gaussian_add(gaussian_add(partial(5),partial(6)),gaussian_add(partial(7),partial(8)))
      total=gaussian_add(left,right)
      do i=whole+1,n
        total=gaussian_add(total,values(i))
      end do
    else
      split=n/2;split=split-mod(split,8)
      total=gaussian_add(gaussian_sum(values(:split)),gaussian_sum(values(split+1:)))
    end if
  end function
  function gaussian_axis_sum(values)result(total)
    real(dp),intent(in)::values(:,:)
    real(dp)::total(size(values,2))
    integer::i
    total=0
    if(size(values,2)==1)then
      total(1)=gaussian_sum(values(:,1))
    else
      do i=1,size(values,1)
        total=gaussian_add(total,values(i,:))
      end do
    end if
  end function
  subroutine gaussian_fit(self,x,y,sample_weight)
    class(gaussian_nb), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    call check_xy(x,size(y))
    if(allocated(self%classes_)) deallocate(self%classes_)
    if(allocated(self%theta_)) deallocate(self%theta_,self%var_,self%class_prior_,self%class_count_)
    call self%partial_fit(x,y,unique_labels(y),sample_weight)
  end subroutine

  subroutine gaussian_partial_fit(self,x,y,classes,sample_weight)
    class(gaussian_nb), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    integer, intent(in), optional :: classes(:)
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp) :: weights(size(y)),mean(size(x,2)),variance(size(x,2)),new_mean(size(x,2)),new_var(size(x,2))
    real(dp) :: delta(size(x,2)),mass,old,total,overall,limit,max_feature
    integer, allocatable :: labels(:),rows(:)
    integer :: i,j,k,n,p
    logical :: first
    call check_xy(x,size(y)); n=size(y); p=size(x,2)
    call require(ieee_is_finite(self%var_smoothing),'Gaussian NB smoothing must be finite')
    call require(self%var_smoothing>=0,'negative variance smoothing')
    weights=1; limit=sqrt(huge(1._dp))/16
    if(present(sample_weight)) then
      call require(size(sample_weight)==n,'Gaussian NB sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'Gaussian NB sample weights must be finite')
      call require(maxval(abs(sample_weight))<=limit/n,'Gaussian NB weight mass exceeds working range')
      weights=sample_weight
    end if
    first=.not.allocated(self%classes_)
    if(first) then
      call require(present(classes),'first Gaussian NB partial_fit requires classes')
      call require(size(classes)>0,'Gaussian NB classes must not be empty')
      self%classes_=unique_labels(classes); k=size(self%classes_); self%n_features_in_=p
      if(allocated(self%theta_)) deallocate(self%theta_,self%var_,self%class_prior_,self%class_count_)
      allocate(self%theta_(k,p),self%var_(k,p),self%class_prior_(k),self%class_count_(k))
      self%theta_=0; self%var_=0; self%class_count_=0; self%class_prior_=0
      if(allocated(self%priors)) then
        call require(size(self%priors)==k,'Gaussian NB prior length mismatch')
        call require(all(ieee_is_finite(self%priors)),'Gaussian NB priors must be finite')
        call require(all(self%priors>=0),'Gaussian NB priors must be nonnegative')
        call require(maxval(self%priors)<=2,'Gaussian NB priors must sum to one')
        call require(abs(sum(self%priors)-1)<=1.e-8_dp+1.e-5_dp,'Gaussian NB priors must sum to one')
        self%class_prior_=self%priors
      end if
    else
      call require(p==self%n_features_in_,'Gaussian NB partial_fit feature count mismatch')
      if(present(classes)) then
        call require(size(classes)>0,'Gaussian NB classes must not be empty')
        labels=unique_labels(classes)
        call require(size(labels)==size(self%classes_),'Gaussian NB partial_fit classes changed')
        call require(all(labels==self%classes_),'Gaussian NB partial_fit classes changed')
      end if
    end if
    do i=1,n
      call require(any(self%classes_==y(i)),'Gaussian NB target is outside declared classes')
    end do
    overall=gaussian_sum(abs(self%class_count_))
    call require(gaussian_sum(abs(weights))<=limit-overall,'Gaussian NB cumulative weight mass exceeds working range')
    max_feature=maxval(abs(x))
    call require(max_feature<=huge(1._dp)/(16*real(n,dp)),'Gaussian NB feature mass exceeds working range')
    if(max_feature>1) call require(max(1._dp,gaussian_sum(abs(weights)))<=huge(1._dp)/16/max_feature, &
      'Gaussian NB weighted feature mass exceeds working range')
    mean=gaussian_axis_sum(x)/n
    do j=1,p
      call require(maxval(abs(x(:,j)-mean(j)))<=sqrt(huge(1._dp)/(16*real(n,dp))), &
        'Gaussian NB variance exceeds working range')
    end do
    variance=gaussian_axis_sum((x-spread(mean,1,n))**2)/n
    ! sklearn uses unweighted batch variance for smoothing, even for weighted updates.
    mass=maxval(variance)
    if(mass>1._dp/16) call require(self%var_smoothing<=huge(1._dp)/16/mass, &
      'Gaussian NB smoothing exceeds working range')
    self%epsilon_=self%var_smoothing*mass
    ! Preserve the pinned source's subtraction of the CURRENT batch epsilon.
    if(.not.first) self%var_=gaussian_subtract(self%var_,self%epsilon_)
    do i=1,size(self%classes_)
      rows=pack([(j,j=1,n)],y==self%classes_(i)); if(size(rows)==0) cycle
      mass=gaussian_sum(weights(rows)); old=self%class_count_(i)
      ! Source np.isclose(n_new,0) skips moment updates, but still counts tiny weights.
      if(.not.present(sample_weight).or.abs(mass)>1.e-8_dp) then
        new_mean=gaussian_divide(gaussian_axis_sum(gaussian_multiply(spread(weights(rows),2,p),x(rows,:))),mass)
        call require(all(ieee_is_finite(new_mean)),'Gaussian NB variance exceeds working range')
        do j=1,p
          call require(maxval(abs(x(rows,j)-new_mean(j)))<=sqrt(huge(1._dp)/(4*real(n,dp))), &
            'Gaussian NB variance exceeds working range')
        end do
        new_var=gaussian_divide(gaussian_axis_sum(gaussian_multiply(spread(weights(rows),2,p), &
          gaussian_multiply(x(rows,:)-spread(new_mean,1,size(rows)),x(rows,:)-spread(new_mean,1,size(rows))))),mass)
        if(old==0) then
          self%theta_(i,:)=new_mean; self%var_(i,:)=new_var
        else
          total=old+mass;delta=gaussian_subtract(self%theta_(i,:),new_mean)
          if(all(ieee_is_finite(delta)))call require(maxval(abs(delta))<=sqrt(huge(1._dp)/16), &
            'Gaussian NB mean separation exceeds working range')
          self%theta_(i,:)=gaussian_divide(gaussian_add(gaussian_multiply(mass,new_mean), &
            gaussian_multiply(old,self%theta_(i,:))),total)
          self%var_(i,:)=gaussian_divide(gaussian_add(gaussian_add(gaussian_multiply(old,self%var_(i,:)), &
            gaussian_multiply(mass,new_var)),gaussian_multiply(gaussian_divide(mass*old,total), &
            gaussian_multiply(delta,delta))),total)
        end if
      end if
      self%class_count_(i)=old+mass
    end do
    self%var_=gaussian_add(self%var_,self%epsilon_)
    do i=1,size(self%classes_)
      do j=1,p
        if(ieee_is_finite(self%var_(i,j)))call require(abs(self%var_(i,j))<=huge(1._dp)/8, &
          'Gaussian NB variance exceeds working range')
      end do
    end do
    if(.not.allocated(self%priors)) then
      overall=gaussian_sum(self%class_count_)
      self%class_prior_=gaussian_divide(self%class_count_,overall)
    end if
  end subroutine

  function gaussian_joint(self,x) result(joint)
    class(gaussian_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: joint(:,:)
    real(dp)::normalizer,distance,difference(size(x,2))
    integer::i,c
    call require(allocated(self%theta_),'gaussian_nb is not fitted')
    call check_xy(transpose(x),size(self%theta_,2));allocate(joint(size(x,1),size(self%classes_)))
    do c=1,size(self%classes_)
      normalizer=gaussian_multiply(-.5_dp,gaussian_sum(discrete_log(gaussian_multiply(2*acos(-1._dp),self%var_(c,:)))))
      do i=1,size(x,1)
        difference=gaussian_subtract(x(i,:),self%theta_(c,:))
        distance=gaussian_sum(gaussian_divide(gaussian_multiply(difference,difference),self%var_(c,:)))
        joint(i,c)=gaussian_add(discrete_log(self%class_prior_(c)),gaussian_subtract(normalizer,gaussian_multiply(.5_dp,distance)))
      end do
    end do
  end function

  function gaussian_log_proba(self,x) result(logp)
    class(gaussian_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: logp(:,:)
    integer :: i
    logp=gaussian_joint(self,x)
    do i=1,size(x,1)
      if(any(ieee_is_nan(logp(i,:)))) then
        logp(i,:)=ieee_value(0._dp,ieee_quiet_nan)
      else if(any(logp(i,:)==ieee_value(0._dp,ieee_positive_inf)))then
        where(logp(i,:)==ieee_value(0._dp,ieee_positive_inf))
          logp(i,:)=ieee_value(0._dp,ieee_quiet_nan)
        elsewhere
          logp(i,:)=ieee_value(0._dp,ieee_negative_inf)
        end where
      else if(maxval(logp(i,:))==ieee_value(0._dp,ieee_negative_inf)) then
        logp(i,:)=ieee_value(0._dp,ieee_quiet_nan)
      else
        logp(i,:)=logp(i,:)-nb_logsumexp(logp(i,:))
      end if
    end do
  end function
  function gaussian_proba(self,x) result(p)
    class(gaussian_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: p(:,:)
    p=exp(self%predict_log_proba(x))
  end function
  function gaussian_predict(self,x) result(y)
    class(gaussian_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: y(size(x,1)),i,c,index
    real(dp), allocatable :: p(:,:)
    p=gaussian_joint(self,x)
    do i=1,size(y)
      index=0
      do c=1,size(self%classes_)
        if(ieee_is_nan(p(i,c))) then
          index=c; exit
        end if
      end do
      if(index==0) index=maxloc(p(i,:),dim=1)
      y(i)=self%classes_(index)
    end do
  end function
  real(dp) function gaussian_score(self,x,y,sample_weight) result(v)
    class(gaussian_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    v=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  function discrete_alpha(self,p) result(alpha)
    class(multinomial_nb), intent(in) :: self
    integer, intent(in) :: p
    real(dp) :: alpha(p)
    if(allocated(self%alpha_per_feature)) then
      call require(size(self%alpha_per_feature)==p,'NB alpha_per_feature length mismatch')
      call require(all(ieee_is_finite(self%alpha_per_feature)),'NB alpha must be finite')
      call require(all(self%alpha_per_feature>=0),'NB alpha must be nonnegative')
      alpha=self%alpha_per_feature
    else
      call require(ieee_is_finite(self%alpha),'NB alpha must be finite')
      call require(self%alpha>=0,'NB alpha must be nonnegative')
      alpha=self%alpha
    end if
    if(.not.self%force_alpha) alpha=max(alpha,1.e-10_dp)
  end function
  subroutine discrete_controls(self,x)
    class(multinomial_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: alpha(size(x,2))
    call check_x(x);alpha=discrete_alpha(self,size(x,2))
    select type(self)
    class is(bernoulli_nb)
      if(self%binarize)then
        call require(ieee_is_finite(self%binarize_threshold),'Bernoulli NB threshold must be finite')
        call require(self%binarize_threshold>=0,'Bernoulli NB threshold must be nonnegative')
      end if
    class default
      call require(all(x>=0),'discrete NB requires nonnegative data')
    end select
  end subroutine
  elemental real(dp) function discrete_log(value) result(logged)
    real(dp), intent(in) :: value
    if(ieee_is_nan(value))then
      logged=value
    else if(value<0) then
      logged=ieee_value(0._dp,ieee_quiet_nan)
    else if(value==0) then
      logged=ieee_value(0._dp,ieee_negative_inf)
    else
      logged=log(value)
    end if
  end function
  impure elemental real(dp) function discrete_log_difference(a,b) result(value)
    real(dp),intent(in)::a,b
    value=ieee_difference(discrete_log(a),discrete_log(b))
  end function
  elemental real(dp) function discrete_ratio(numerator,denominator) result(value)
    real(dp),intent(in)::numerator,denominator
    logical::infinite
    infinite=.false.
    if(denominator==0)then
      if(numerator==0)then
        value=ieee_value(0._dp,ieee_quiet_nan);return
      end if
      infinite=.true.
    else if(abs(denominator)<1)then
      infinite=abs(numerator)>abs(denominator)*huge(1._dp)
    end if
    if(infinite)then
      if(sign(1._dp,numerator)==sign(1._dp,denominator))then
        value=ieee_value(0._dp,ieee_positive_inf)
      else
        value=ieee_value(0._dp,ieee_negative_inf)
      end if
    else
      value=numerator/denominator
    end if
  end function
  subroutine discrete_update(self)
    class(multinomial_nb), intent(inout) :: self
    real(dp), allocatable :: counts(:,:),alpha(:)
    real(dp) :: total,denominator
    integer :: c,k,p,j,rows,source_class,alpha_class
    k=size(self%classes_);p=self%n_features_in_;alpha=discrete_alpha(self,p)
    call require(all(self%feature_count_<=spread(huge(1._dp)-alpha,1,k)), &
      'NB smoothed count exceeds numeric range')
    select type(self)
    class is(bernoulli_nb)
      rows=k
      if(allocated(self%alpha_per_feature))then
        ! sklearn 1.6.1 adds alpha to class_count before reshaping. Preserve
        ! that broadcasting, including its single-class expansion artifact.
        call require(k==p.or.k==1.or.p==1,'Bernoulli NB vector alpha cannot broadcast with class counts')
        rows=max(k,p)
      end if
      call require(all(alpha<=huge(1._dp)/2),'NB smoothed count exceeds numeric range')
      counts=self%feature_count_+spread(alpha,1,k)
      if(allocated(self%feature_log_prob_)) deallocate(self%feature_log_prob_)
      allocate(self%feature_log_prob_(rows,p))
      do c=1,rows
        source_class=min(c,k);alpha_class=1
        if(allocated(self%alpha_per_feature))alpha_class=min(c,p)
        call require(self%class_count_(source_class)<=huge(1._dp)-2*alpha(alpha_class), &
          'NB smoothed count exceeds numeric range')
        denominator=self%class_count_(source_class)+2*alpha(alpha_class)
        self%feature_log_prob_(c,:)=discrete_log_difference(counts(source_class,:),denominator)
      end do
    class is(complement_nb)
      call require(maxval(abs(self%feature_count_))<=huge(1._dp)/k,'NB feature total exceeds numeric range')
      self%feature_all_=sum(self%feature_count_,dim=1)
      call require(all(self%feature_all_<=huge(1._dp)-alpha),'NB smoothed count exceeds numeric range')
      ! Match source addition before subtraction, including lost tiny smoothing.
      allocate(counts(k,p))
      do j=1,p
        do c=1,k
          counts(c,j)=discrete_count_add(discrete_count_add(self%feature_all_(j),alpha(j)),-self%feature_count_(c,j))
        end do
      end do
      call require(maxval(abs(counts))<=huge(1._dp)/p,'NB smoothed total exceeds numeric range')
      if(allocated(self%feature_log_prob_)) deallocate(self%feature_log_prob_)
      allocate(self%feature_log_prob_(k,p))
      do c=1,k
        denominator=discrete_numpy_sum(counts(c,:))
        self%feature_log_prob_(c,:)=-discrete_log(discrete_ratio(counts(c,:),denominator))
        if(.not.self%norm) cycle
        if(any(ieee_is_nan(self%feature_log_prob_(c,:))))then
          self%feature_log_prob_(c,:)=ieee_value(0._dp,ieee_quiet_nan);cycle
        end if
        if(any(.not.ieee_is_finite(self%feature_log_prob_(c,:)))) then
          do j=1,p
            if(ieee_is_finite(self%feature_log_prob_(c,j))) then
              self%feature_log_prob_(c,j)=0
            else
              self%feature_log_prob_(c,j)=ieee_value(0._dp,ieee_quiet_nan)
            end if
          end do
        else
          denominator=discrete_numpy_sum(self%feature_log_prob_(c,:))
          self%feature_log_prob_(c,:)=discrete_ratio(self%feature_log_prob_(c,:),denominator)
        end if
      end do
    class default
      counts=self%feature_count_+spread(alpha,1,k)
      call require(maxval(abs(counts))<=huge(1._dp)/p,'NB smoothed total exceeds numeric range')
      if(allocated(self%feature_log_prob_)) deallocate(self%feature_log_prob_)
      allocate(self%feature_log_prob_(k,p))
      do c=1,k
        denominator=discrete_numpy_sum(counts(c,:))
        self%feature_log_prob_(c,:)=discrete_log_difference(counts(c,:),denominator)
      end do
    end select
    if(allocated(self%class_prior)) then
      call require(size(self%class_prior)==k,'NB class_prior must match class count')
      call require(all(ieee_is_finite(self%class_prior)),'NB class_prior must be finite')
      call require(all(self%class_prior>=0),'NB class_prior must be nonnegative')
      self%class_log_prior_=discrete_log(self%class_prior)
    else if(.not.self%fit_prior) then
      self%class_log_prior_=spread(-log(real(k,dp)),1,k)
    else
      call require(maxval(abs(self%class_count_))<=huge(1._dp)/k,'NB class total exceeds numeric range')
      total=discrete_numpy_sum(self%class_count_)
      self%class_log_prior_=discrete_log_difference(self%class_count_,total)
    end if
  end subroutine
  function discrete_label_rows(y,classes)result(rows)
    ! sklearn label_binarize followed by _BaseDiscreteNB's one-column
    ! expansion: unknown binary labels become negatives, unknown multiclass
    ! labels contribute no indicator, and a single declared class receives all.
    integer,intent(in)::y(:),classes(:)
    integer,allocatable::rows(:)
    integer::i,k
    k=size(classes);allocate(rows(size(y)))
    if(k==1)then
      rows=1
    else if(k==2.and.size(unique_labels(y))<=2)then
      rows=merge(2,1,y==classes(2))
    else
      do i=1,size(y)
        rows(i)=label_index(classes,y(i))
      end do
    end if
  end function
  subroutine discrete_partial_fit(self,x,y,classes,sample_weight)
    class(multinomial_nb), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    integer, optional, intent(in) :: classes(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    integer, allocatable :: labels(:),encoded(:)
    real(dp), allocatable :: data(:,:),weights(:),contribution(:),indicators(:)
    real(dp),allocatable::batch_features(:,:),batch_classes(:)
    integer :: i,c,k,p,j
    call check_xy(x,size(y));call discrete_controls(self,x);p=size(x,2)
    if(.not.allocated(self%classes_)) then
      call require(present(classes),'NB first partial_fit requires classes')
      self%classes_=unique_labels(classes);k=size(self%classes_);self%n_features_in_=p
      allocate(self%feature_count_(k,p),self%class_count_(k));self%feature_count_=0;self%class_count_=0
    else
      if(present(classes)) then
        labels=unique_labels(classes)
        call require(size(labels)==size(self%classes_),'NB classes changed between partial_fit calls')
        call require(all(labels==self%classes_),'NB classes changed between partial_fit calls')
      end if
      call require(p==self%n_features_in_,'NB feature count changed between partial_fit calls')
    end if
    weights=spread(1._dp,1,size(y))
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y),'NB sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'NB sample weights must be finite')
      weights=sample_weight
    end if
    data=x
    select type(self)
    class is(bernoulli_nb)
      if(self%binarize)data=merge(1._dp,0._dp,x>self%binarize_threshold)
    end select
    k=size(self%classes_);allocate(batch_features(k,p),batch_classes(k))
    batch_features=0;batch_classes=0;encoded=discrete_label_rows(y,self%classes_)
    do i=1,size(y)
      c=encoded(i);if(c==0)cycle
      if(abs(weights(i))>1) call require(all(abs(data(i,:))<=huge(1._dp)/abs(weights(i))),'NB weighted count exceeds numeric range')
      contribution=weights(i)*data(i,:)
      do j=1,p
        batch_features(c,j)=discrete_count_add(batch_features(c,j),contribution(j))
      end do
      batch_classes(c)=discrete_count_add(batch_classes(c),weights(i))
    end do
    if(k==1)batch_classes(1)=discrete_numpy_sum(weights)
    allocate(indicators(size(y)))
    do c=1,k
      indicators=0
      where(encoded==c)indicators=weights
      do j=1,p
        batch_features(c,j)=discrete_dense_count(indicators,data(:,j),k,p,c,j)
        call require(ieee_is_finite(batch_features(c,j)),'NB batch count exceeds numeric range')
      end do
      self%class_count_(c)=discrete_count_add(self%class_count_(c),batch_classes(c))
      do j=1,p
        self%feature_count_(c,j)=discrete_count_add(self%feature_count_(c,j),batch_features(c,j))
      end do
    end do
    call discrete_update(self)
  end subroutine
  real(dp) function discrete_count_add(current,contribution)result(value)
    real(dp),intent(in)::current,contribution
    if(contribution>=0)then
      call require(current<=huge(1._dp)-contribution,'NB accumulated count exceeds numeric range')
    else
      call require(current>=-huge(1._dp)-contribution,'NB accumulated count exceeds numeric range')
    end if
    value=current+contribution
  end function
  recursive real(dp) function discrete_numpy_sum(values) result(total)
    ! NumPy 2.2.6 loops_utils.h.src pairwise reduction; retained NumPy BSD notice.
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
      total=discrete_numpy_sum(values(:split))+discrete_numpy_sum(values(split+1:))
    end if
  end function
  real(dp) function discrete_dense_count(u,v,k,p,c,j)result(value)
    ! OpenBLAS NT-small and GEMV-N order for the source Y.T @ X count.
    real(dp),intent(in)::u(:),v(:)
    integer,intent(in)::k,p,c,j
    real(dp)::part
    integer::i,whole,dim,index
    value=0
    if(k>1.and.p>1)then
      do i=1,size(u)
        value=ieee_fma(u(i),v(i),value)
      end do
    else if(k==1.and.p==1)then
      value=kernel_blas_inner_product(u,v)
    else
      dim=max(k,p);index=c;if(k==1)index=j
      whole=size(u)-mod(size(u),4)
      if(index<=dim-mod(dim,4))then
        do i=1,whole,4
          part=ieee_fma(u(i+1),v(i+1),u(i)*v(i))
          part=ieee_fma(u(i+2),v(i+2),part)
          part=ieee_fma(u(i+3),v(i+3),part);value=value+part
        end do
        i=whole+1
        if(mod(size(u),4)>=2)then
          part=ieee_fma(u(i),v(i),u(i+1)*v(i+1));value=value+part;i=i+2
        end if
        if(i<=size(u))value=value+u(i)*v(i)
      else if(dim<=3)then
        do i=1,whole,2
          part=ieee_fma(u(i),v(i),u(i+1)*v(i+1));value=value+part
        end do
        do i=whole+1,size(u)
          value=value+u(i)*v(i)
        end do
      else
        do i=1,size(u)
          value=ieee_fma(u(i),v(i),value)
        end do
      end if
    end if
  end function
  subroutine multinomial_fit(self,x,y,sample_weight)
    class(multinomial_nb), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    if(allocated(self%classes_)) deallocate(self%classes_)
    if(allocated(self%feature_count_)) deallocate(self%feature_count_)
    if(allocated(self%class_count_)) deallocate(self%class_count_)
    if(allocated(self%feature_log_prob_)) deallocate(self%feature_log_prob_)
    if(allocated(self%class_log_prior_)) deallocate(self%class_log_prior_)
    select type(self)
    class is(complement_nb)
      if(allocated(self%feature_all_)) deallocate(self%feature_all_)
    end select
    self%n_features_in_=0
    call self%partial_fit(x,y,unique_labels(y),sample_weight)
  end subroutine
  subroutine bernoulli_fit(self,x,y,sample_weight)
    class(bernoulli_nb), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    call multinomial_fit(self,x,y,sample_weight)
  end subroutine
  subroutine complement_fit(self,x,y,sample_weight)
    class(complement_nb), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    call multinomial_fit(self,x,y,sample_weight)
  end subroutine
  elemental real(dp) function discrete_add(a,b) result(value)
    real(dp), intent(in) :: a,b
    if(ieee_is_nan(a).or.ieee_is_nan(b)) then
      value=ieee_value(0._dp,ieee_quiet_nan)
    else if(.not.ieee_is_finite(a).and..not.ieee_is_finite(b)) then
      if(sign(1._dp,a)/=sign(1._dp,b)) then
        value=ieee_value(0._dp,ieee_quiet_nan)
      else
        value=a
      end if
    else
      value=a+b
    end if
  end function
  function discrete_dot(x,weights) result(joint)
    real(dp), intent(in) :: x(:,:),weights(:,:)
    real(dp), allocatable :: joint(:,:)
    real(dp) :: value
    logical :: positive,negative,undefined
    integer :: i,c,j
    if(all(ieee_is_finite(weights))) then
      joint=matmul(x,transpose(weights));return
    end if
    allocate(joint(size(x,1),size(weights,1)))
    do c=1,size(weights,1)
      if(any(ieee_is_nan(weights(c,:)))) then
        joint(:,c)=ieee_value(0._dp,ieee_quiet_nan);cycle
      end if
      do i=1,size(x,1)
        value=0;positive=.false.;negative=.false.;undefined=.false.
        do j=1,size(x,2)
          if(ieee_is_finite(weights(c,j))) then
            value=value+x(i,j)*weights(c,j)
          else if(x(i,j)==0) then
            undefined=.true.
          else if((weights(c,j)>0).eqv.(x(i,j)>0)) then
            positive=.true.
          else
            negative=.true.
          end if
        end do
        if(undefined.or.(positive.and.negative)) then
          joint(i,c)=ieee_value(0._dp,ieee_quiet_nan)
        else if(positive) then
          joint(i,c)=ieee_value(0._dp,ieee_positive_inf)
        else if(negative) then
          joint(i,c)=ieee_value(0._dp,ieee_negative_inf)
        else
          joint(i,c)=value
        end if
      end do
    end do
  end function
  function multinomial_joint(self,x) result(joint)
    class(multinomial_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: joint(:,:)
    call require(allocated(self%feature_log_prob_),'NB is not fitted')
    call check_xy(transpose(x),size(self%feature_log_prob_,2))
    ! Source checks nonnegativity while counting training data, not querying.
    joint=discrete_add(discrete_dot(x,self%feature_log_prob_),spread(self%class_log_prior_,1,size(x,1)))
  end function
  function bernoulli_joint(self,x) result(joint)
    class(bernoulli_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: joint(:,:),negative(:,:),binary(:,:),weights(:,:),base(:)
    integer :: c,j
    call require(allocated(self%feature_log_prob_),'NB is not fitted')
    call check_xy(transpose(x),size(self%feature_log_prob_,2))
    binary=x
    if(self%binarize)binary=merge(1._dp,0._dp,x>self%binarize_threshold)
    allocate(negative(size(self%feature_log_prob_,1),size(x,2)),weights(size(self%feature_log_prob_,1),size(x,2)))
    base=spread(ieee_value(0._dp,ieee_quiet_nan),1,size(self%feature_log_prob_,1))
    weights=ieee_value(0._dp,ieee_quiet_nan)
    do c=1,size(self%feature_log_prob_,1)
      if(any(ieee_is_nan(self%feature_log_prob_(c,:)))) cycle
      if(any(self%feature_log_prob_(c,:)>0))cycle
      negative(c,:)=1-exp(self%feature_log_prob_(c,:))
      negative(c,:)=discrete_log(negative(c,:))
      do j=1,size(x,2)
        weights(c,j)=ieee_difference(self%feature_log_prob_(c,j),negative(c,j))
      end do
      base(c)=discrete_add(sum(negative(c,:)),self%class_log_prior_(min(c,size(self%classes_))))
    end do
    joint=discrete_add(discrete_dot(binary,weights),spread(base,1,size(x,1)))
  end function
  function complement_joint(self,x) result(joint)
    class(complement_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: joint(:,:)
    call require(allocated(self%feature_log_prob_),'NB is not fitted')
    call check_xy(transpose(x),size(self%feature_log_prob_,2))
    ! Signed query features are valid for Source's linear log likelihood.
    joint=discrete_dot(x,self%feature_log_prob_)
    if(size(self%classes_)==1) joint=discrete_add(joint,spread(self%class_log_prior_,1,size(x,1)))
  end function
  function discrete_log_proba(self,x) result(logp)
    class(multinomial_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: logp(:,:)
    logp=self%joint_log_likelihood(x)
    call discrete_normalize(logp)
  end function
  function discrete_proba(self,x) result(p)
    class(multinomial_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: p(:,:)
    p=exp(self%predict_log_proba(x))
  end function
  function discrete_predict(self,x) result(y)
    class(multinomial_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: y(size(x,1)),i,c,index
    real(dp), allocatable :: p(:,:)
    p=self%joint_log_likelihood(x)
    do i=1,size(y)
      index=0
      do c=1,size(p,2)
        if(ieee_is_nan(p(i,c))) then
          index=c;exit
        end if
      end do
      if(index==0) index=maxloc(p(i,:),dim=1)
      call require(index<=size(self%classes_),'NB predicted probability column has no class label')
      y(i)=self%classes_(index)
    end do
  end function
  real(dp) function discrete_score(self,x,y,sample_weight) result(v)
    class(multinomial_nb), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    v=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
  subroutine discrete_normalize(logp)
    real(dp), intent(inout) :: logp(:,:)
    integer :: i
    do i=1,size(logp,1)
      if(any(ieee_is_nan(logp(i,:)))) then
        logp(i,:)=ieee_value(0._dp,ieee_quiet_nan)
      else if(any(logp(i,:)==ieee_value(0._dp,ieee_positive_inf))) then
        where(logp(i,:)==ieee_value(0._dp,ieee_positive_inf))
          logp(i,:)=ieee_value(0._dp,ieee_quiet_nan)
        elsewhere
          logp(i,:)=ieee_value(0._dp,ieee_negative_inf)
        end where
      else if(all(logp(i,:)==ieee_value(0._dp,ieee_negative_inf))) then
        logp(i,:)=ieee_value(0._dp,ieee_quiet_nan)
      else
        logp(i,:)=logp(i,:)-nb_logsumexp(logp(i,:))
      end if
    end do
  end subroutine
  subroutine discrete_sparse_check(self,x)
    class(multinomial_nb), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'NB sparse X must be nonempty')
    call require(all(ieee_is_finite(x%data)),'NB sparse X contains NaN or infinity')
    select type(self)
    class is(bernoulli_nb)
      if(self%binarize)then
        call require(ieee_is_finite(self%binarize_threshold),'Bernoulli NB threshold must be finite')
        call require(self%binarize_threshold>=0,'Bernoulli NB threshold must be nonnegative')
      end if
    class default
      call require(all(x%data>=0),'sparse discrete NB requires nonnegative data')
    end select
  end subroutine
  function discrete_sparse_data(self,x) result(data)
    class(multinomial_nb), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    type(csr_matrix) :: data
    integer :: i,j,n,position
    select type(self)
    class is(bernoulli_nb)
      if(.not.self%binarize)then
        data=x;return
      end if
      ! Source binarizes stored entries before eliminating zeros; duplicates stay.
      n=count(x%data>self%binarize_threshold)
      data%n_rows=x%n_rows;data%n_cols=x%n_cols
      allocate(data%indptr(x%n_rows+1),data%indices(n),data%data(n));position=1;data%indptr(1)=1
      do i=1,x%n_rows
        do j=x%indptr(i),x%indptr(i+1)-1
          if(x%data(j)<=self%binarize_threshold) cycle
          data%indices(position)=x%indices(j);data%data(position)=1;position=position+1
        end do
        data%indptr(i+1)=position
      end do
    class default
      data=x
    end select
  end function
  subroutine discrete_partial_fit_sparse(self,x,y,classes,sample_weight)
    class(multinomial_nb), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    integer, intent(in) :: y(:)
    integer, intent(in), optional :: classes(:)
    real(dp), intent(in), optional :: sample_weight(:)
    type(csr_matrix) :: data
    integer, allocatable :: labels(:),encoded(:)
    real(dp), allocatable :: weights(:),alpha(:)
    real(dp) :: contribution
    real(dp),allocatable::batch_features(:,:),batch_classes(:)
    integer :: i,c,k,p,j,column
    call discrete_sparse_check(self,x)
    call require(x%n_rows==size(y),'NB sparse X and y sample counts differ')
    p=x%n_cols;alpha=discrete_alpha(self,p)
    if(.not.allocated(self%classes_)) then
      call require(present(classes),'NB first partial_fit requires classes')
      self%classes_=unique_labels(classes);k=size(self%classes_);self%n_features_in_=p
      allocate(self%feature_count_(k,p),self%class_count_(k));self%feature_count_=0;self%class_count_=0
    else
      if(present(classes)) then
        labels=unique_labels(classes)
        call require(size(labels)==size(self%classes_),'NB classes changed between partial_fit calls')
        call require(all(labels==self%classes_),'NB classes changed between partial_fit calls')
      end if
      call require(p==self%n_features_in_,'NB feature count changed between partial_fit calls')
    end if
    weights=spread(1._dp,1,size(y))
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y),'NB sample weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'NB sample weights must be finite')
      weights=sample_weight
    end if
    data=discrete_sparse_data(self,x)
    k=size(self%classes_);allocate(batch_features(k,p),batch_classes(k))
    batch_features=0;batch_classes=0;encoded=discrete_label_rows(y,self%classes_)
    do i=1,size(y)
      c=encoded(i);if(c==0)cycle
      batch_classes(c)=discrete_count_add(batch_classes(c),weights(i))
      do j=data%indptr(i),data%indptr(i+1)-1
        column=data%indices(j)
        if(weights(i)>1) call require(abs(data%data(j))<=huge(1._dp)/weights(i),'NB weighted count exceeds numeric range')
        contribution=weights(i)*data%data(j)
        batch_features(c,column)=discrete_count_add(batch_features(c,column),contribution)
      end do
    end do
    if(k==1)batch_classes(1)=discrete_numpy_sum(weights)
    do c=1,k
      self%class_count_(c)=discrete_count_add(self%class_count_(c),batch_classes(c))
      do j=1,p
        self%feature_count_(c,j)=discrete_count_add(self%feature_count_(c,j),batch_features(c,j))
      end do
    end do
    call discrete_update(self)
  end subroutine
  subroutine discrete_fit_sparse(self,x,y,sample_weight)
    class(multinomial_nb), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    integer, intent(in) :: y(:)
    real(dp), intent(in), optional :: sample_weight(:)
    if(allocated(self%classes_)) deallocate(self%classes_)
    if(allocated(self%feature_count_)) deallocate(self%feature_count_)
    if(allocated(self%class_count_)) deallocate(self%class_count_)
    if(allocated(self%feature_log_prob_)) deallocate(self%feature_log_prob_)
    if(allocated(self%class_log_prior_)) deallocate(self%class_log_prior_)
    select type(self)
    class is(complement_nb)
      if(allocated(self%feature_all_)) deallocate(self%feature_all_)
    end select
    self%n_features_in_=0
    call self%partial_fit(x,y,unique_labels(y),sample_weight)
  end subroutine
  subroutine discrete_sparse_query(self,x)
    class(multinomial_nb), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    call require(allocated(self%feature_log_prob_),'NB is not fitted')
    ! Training count validation is stricter than prediction validation.
    ! In particular a chain's log-probability features can be negative.
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'NB sparse X must be nonempty')
    call require(all(ieee_is_finite(x%data)),'NB sparse X contains NaN or infinity')
    select type(self)
    class is(bernoulli_nb)
      if(self%binarize)then
        call require(ieee_is_finite(self%binarize_threshold),'Bernoulli NB threshold must be finite')
        call require(self%binarize_threshold>=0,'Bernoulli NB threshold must be nonnegative')
      end if
    end select
    call require(x%n_cols==self%n_features_in_,'NB sparse query feature count mismatch')
  end subroutine
  function multinomial_joint_sparse(self,x) result(joint)
    class(multinomial_nb), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable :: joint(:,:)
    call discrete_sparse_query(self,x)
    joint=discrete_add(x%matmul(transpose(self%feature_log_prob_)),spread(self%class_log_prior_,1,x%n_rows))
  end function
  function complement_joint_sparse(self,x) result(joint)
    class(complement_nb), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable :: joint(:,:)
    call discrete_sparse_query(self,x)
    joint=x%matmul(transpose(self%feature_log_prob_))
    if(size(self%classes_)==1) joint=discrete_add(joint,spread(self%class_log_prior_,1,x%n_rows))
  end function
  function bernoulli_joint_sparse(self,x) result(joint)
    class(bernoulli_nb), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    type(csr_matrix) :: data
    real(dp), allocatable :: joint(:,:),negative(:),weights(:,:),base(:)
    integer :: c,j,k,p
    call discrete_sparse_query(self,x);data=discrete_sparse_data(self,x)
    k=size(self%feature_log_prob_,1);p=self%n_features_in_
    allocate(weights(k,p),negative(p));weights=ieee_value(0._dp,ieee_quiet_nan)
    base=spread(ieee_value(0._dp,ieee_quiet_nan),1,k)
    do c=1,k
      if(any(ieee_is_nan(self%feature_log_prob_(c,:)))) cycle
      if(any(self%feature_log_prob_(c,:)>0))cycle
      negative=1-exp(self%feature_log_prob_(c,:))
      if(any(negative<0)) cycle
      negative=discrete_log(negative)
      do j=1,p
        weights(c,j)=ieee_difference(self%feature_log_prob_(c,j),negative(j))
      end do
      base(c)=discrete_add(sum(negative),self%class_log_prior_(min(c,size(self%classes_))))
    end do
    joint=discrete_add(data%matmul(transpose(weights)),spread(base,1,x%n_rows))
  end function
  function discrete_log_proba_sparse(self,x) result(logp)
    class(multinomial_nb), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable :: logp(:,:)
    logp=self%joint_log_likelihood(x);call discrete_normalize(logp)
  end function
  function discrete_proba_sparse(self,x) result(probability)
    class(multinomial_nb), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable :: probability(:,:)
    probability=exp(self%predict_log_proba(x))
  end function
  function discrete_predict_sparse(self,x) result(y)
    class(multinomial_nb), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    integer :: y(x%n_rows),i,c,index
    real(dp), allocatable :: joint(:,:)
    joint=self%joint_log_likelihood(x)
    do i=1,size(y)
      index=0
      do c=1,size(joint,2)
        if(ieee_is_nan(joint(i,c))) then
          index=c;exit
        end if
      end do
      if(index==0) index=maxloc(joint(i,:),dim=1)
      call require(index<=size(self%classes_),'NB predicted probability column has no class label')
      y(i)=self%classes_(index)
    end do
  end function
  real(dp) function discrete_score_sparse(self,x,y,sample_weight) result(score)
    class(multinomial_nb), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    integer, intent(in) :: y(:)
    real(dp),optional,intent(in)::sample_weight(:)
    score=accuracy_score(y,self%predict(x),sample_weight=sample_weight)
  end function
end module
