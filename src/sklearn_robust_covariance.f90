! FastMCD, MinCovDet and EllipticEnvelope: sklearn 1.6.1 covariance contracts.
! Native eigensolvers and chi-square inversion; BSD provenance retained in THIRD_PARTY_NOTICES.md.
module sklearn_robust_covariance
  use sklearn_common, only: dp,require,check_x,argsort,symmetric_eigen
  use sklearn_legacy_rng, only: legacy_random_state
  use sklearn_robust_quantiles,only:robust_chi2_isf
  use sklearn_covariance_functions,only:empirical_array
  use sklearn_numpy_ordering,only:numpy_argsort,numpy_argpartition
  use sklearn_boosting_loss,only:numpy_sum=>boosting_sum
  use sklearn_determinant,only:fast_logdet
  use,intrinsic::ieee_exceptions,only:ieee_all,ieee_get_flag,ieee_set_flag,ieee_get_halting_mode,ieee_set_halting_mode
  use sklearn_metrics, only: accuracy_score
  use sklearn_pairwise_distances,only:scipy_mahalanobis
  use ieee_arithmetic, only: ieee_is_finite,ieee_value,ieee_negative_inf,ieee_is_nan,ieee_quiet_nan
  implicit none
  private
  public :: min_cov_det,elliptic_envelope,fast_mcd
  interface fast_mcd
    module procedure fast_mcd_seed,fast_mcd_stream
  end interface
  type :: mcd_candidate
    real(dp), allocatable :: location(:),covariance(:,:),dist(:)
    logical, allocatable :: support(:)
    real(dp) :: determinant=-huge(1._dp)
  end type
  type :: robust_storage
    logical :: assume_centered=.false.,store_precision=.true.
    real(dp) :: support_fraction=0,correction_=1,reweight_threshold_=0
    integer :: random_state=0,n_features_in_=0,rank_=0
    real(dp), allocatable :: location_(:),covariance_(:,:),precision_(:,:),dist_(:)
    real(dp), allocatable :: raw_location_(:),raw_covariance_(:,:)
    logical, allocatable :: support_(:),raw_support_(:)
  contains
    procedure :: correct_covariance=>robust_correct_covariance
    procedure :: reweight_covariance=>robust_reweight_covariance
    procedure :: get_precision
    procedure :: mahalanobis
    procedure :: error_norm
  end type
  type, extends(robust_storage) :: min_cov_det
  contains
    procedure :: fit=>mcd_fit
    procedure :: score=>mcd_score
  end type
  type, extends(robust_storage) :: elliptic_envelope
    real(dp) :: contamination=.1_dp,offset_=0
  contains
    procedure :: fit=>envelope_fit
    procedure :: fit_predict=>envelope_fit_predict
    procedure :: score_samples=>envelope_samples
    procedure :: decision_function=>envelope_decision
    procedure :: predict=>envelope_predict
    procedure :: score=>envelope_score
  end type
contains
  real(dp) function univariate_sum(values)result(value)
    real(dp),intent(in)::values(:)
    integer::first,last
    value=0
    do first=1,size(values),8192
      last=min(first+8191,size(values))
      value=value+numpy_sum(values(first:last))
    end do
  end function
  real(dp) function univariate_mean(values)result(value)
    real(dp),intent(in)::values(:)
    value=univariate_sum(values)/size(values)
  end function
  real(dp) function univariate_variance(values)result(value)
    real(dp),intent(in)::values(:)
    real(dp),allocatable::centered(:)
    centered=values-univariate_mean(values)
    value=univariate_sum(centered*centered)/size(values)
  end function
  function inverse_covariance(covariance,rank) result(precision)
    real(dp), intent(in) :: covariance(:,:)
    integer, optional, intent(out) :: rank
    real(dp) :: precision(size(covariance,1),size(covariance,2))
    real(dp) :: values(size(covariance,1)),vectors(size(covariance,1),size(covariance,2)),cutoff,inverse(size(covariance,1))
    call check_x(covariance)
    call symmetric_eigen(covariance,values,vectors)
    cutoff=epsilon(1._dp)*size(values)*maxval(abs(values)); inverse=0
    where(abs(values)>cutoff) inverse=1/merge(values,1._dp,abs(values)>cutoff)
    precision=matmul(vectors*spread(inverse,1,size(values)),transpose(vectors))
    if(present(rank)) rank=count(abs(values)>cutoff)
  end function
  real(dp) function log_determinant(covariance) result(value)
    real(dp), intent(in) :: covariance(:,:)
    call check_x(covariance)
    value=fast_logdet(covariance)
    call require(.not.ieee_is_nan(value),'MCD covariance determinant is NaN')
    if(.not.ieee_is_finite(value))value=-huge(1._dp)
  end function
  function distances(x,location,precision) result(values)
    real(dp), intent(in) :: x(:,:),location(:),precision(:,:)
    real(dp) :: values(size(x,1)),z(size(x,1),size(x,2))
    z=x-spread(location,1,size(x,1)); values=sum(matmul(z,precision)*z,dim=2)
  end function
  function permutation(rng,n) result(indices)
    type(legacy_random_state), intent(inout) :: rng
    integer, intent(in) :: n
    integer :: indices(n),i,j,temp
    indices=[(i,i=1,n)]
    do i=n,2,-1
      j=rng%integer_index(i); temp=indices(i); indices(i)=indices(j); indices(j)=temp
    end do
  end function
  subroutine concentration_moments(x,ids,candidate)
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::ids(:)
    type(mcd_candidate),intent(inout)::candidate
    real(dp),allocatable::rows(:,:)
    integer::i
    rows=x(ids,:)
    candidate%location=spread(0._dp,1,size(x,2))
    if(size(x,2)==1)then
      candidate%location(1)=univariate_mean(rows(:,1))
    else
      do i=1,size(rows,1)
        candidate%location=candidate%location+rows(i,:)
      end do
      candidate%location=candidate%location/size(rows,1)
    end if
    candidate%covariance=empirical_array(rows)
  end subroutine
  subroutine c_step(x,h,rng,iterations,result,initial)
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: h,iterations
    type(legacy_random_state), intent(inout) :: rng
    type(mcd_candidate), intent(out) :: result
    type(mcd_candidate), optional, intent(in) :: initial
    type(mcd_candidate) :: current,previous
    real(dp) :: precision(size(x,2),size(x,2)),previous_det
    real(dp), allocatable :: previous_dist(:)
    integer, allocatable :: order(:),ids(:)
    integer :: n,left
    n=size(x,1)
    if(present(initial)) then
      precision=inverse_covariance(initial%covariance)
      current%dist=distances(x,initial%location,precision); order=numpy_argpartition(current%dist,h)
    else
      order=permutation(rng,n)
    end if
    ids=order(:h);call concentration_moments(x,ids,current)
    allocate(current%support(n)); current%support=.false.; current%support(ids)=.true.
    current%determinant=log_determinant(current%covariance)
    if(current%determinant==-huge(1._dp)) precision=inverse_covariance(current%covariance)
    previous_det=huge(1._dp); left=iterations
    do while(current%determinant<previous_det.and.left>0.and.current%determinant/=-huge(1._dp))
      previous=current; previous_det=current%determinant
      precision=inverse_covariance(current%covariance)
      current%dist=distances(x,current%location,precision); order=numpy_argpartition(current%dist,h); ids=order(:h)
      call concentration_moments(x,ids,current)
      current%support=.false.; current%support(ids)=.true.
      current%determinant=log_determinant(current%covariance); left=left-1
    end do
    if(allocated(current%dist)) previous_dist=current%dist
    current%dist=distances(x,current%location,precision)
    result=current
    if(current%determinant/=-huge(1._dp).and.previous_det/=huge(1._dp)) then
      if(abs(current%determinant-previous_det)>1.e-8_dp+1.e-5_dp*abs(previous_det).and. &
        current%determinant>previous_det.and.left/=0) then
        result=previous; result%dist=previous_dist
      end if
    end if
  end subroutine
  subroutine select_best(x,h,rng,trials,keep,iterations,selected,initial)
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: h,trials,keep,iterations
    type(legacy_random_state), intent(inout) :: rng
    type(mcd_candidate), allocatable, intent(out) :: selected(:)
    type(mcd_candidate), optional, intent(in) :: initial(:)
    type(mcd_candidate), allocatable :: candidates(:)
    real(dp), allocatable :: determinants(:)
    integer, allocatable :: order(:)
    integer :: total,j
    total=trials
    if(present(initial)) total=size(initial)
    allocate(candidates(total),determinants(total),selected(keep))
    do j=1,total
      if(present(initial)) then
        call c_step(x,h,rng,iterations,candidates(j),initial(j))
      else
        call c_step(x,h,rng,iterations,candidates(j))
      end if
      determinants(j)=candidates(j)%determinant
    end do
    order=numpy_argsort(determinants); selected=candidates(order(:keep))
  end subroutine
  subroutine fast_mcd_seed(x,location,covariance,support,dist,support_fraction,random_state)
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::location(:),covariance(:,:),dist(:)
    logical,allocatable,intent(out)::support(:)
    real(dp),optional,intent(in)::support_fraction
    integer,optional,intent(in)::random_state
    call fast_mcd_core(x,location,covariance,support,dist,support_fraction,random_state)
  end subroutine
  subroutine fast_mcd_stream(x,location,covariance,support,dist,support_fraction,random_state)
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::location(:),covariance(:,:),dist(:)
    logical,allocatable,intent(out)::support(:)
    real(dp),optional,intent(in)::support_fraction
    type(legacy_random_state),target,intent(inout)::random_state
    call fast_mcd_core(x,location,covariance,support,dist,support_fraction,state=random_state)
  end subroutine
  subroutine fast_mcd_core(x,location,covariance,support,dist,support_fraction,random_state,state)
    type(legacy_random_state),optional,target,intent(inout)::state
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable, intent(out) :: location(:),covariance(:,:),dist(:)
    logical, allocatable, intent(out) :: support(:)
    real(dp), optional, intent(in) :: support_fraction
    integer, optional, intent(in) :: random_state
    type(legacy_random_state),target::local_rng
    type(legacy_random_state),pointer::rng
    type(mcd_candidate) :: result
    type(mcd_candidate), allocatable :: initial(:),best(:),group(:),merged(:)
    real(dp) :: fraction,minimum
    real(dp), allocatable :: sorted(:),widths(:),pairs(:),precision(:,:)
    integer, allocatable :: order(:),selection(:),shuffle(:),ids(:)
    integer :: n,p,h,seed,parts,part_size,h_part,trials,j,merged_size,h_merged,keep
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call check_x(x); n=size(x,1); p=size(x,2)
    call require(n>=2,'FastMCD requires at least two samples')
    fraction=0; if(present(support_fraction)) fraction=support_fraction
    call require(ieee_is_finite(fraction),'MCD support_fraction must be finite and in [0,1]')
    call require(fraction>=0.and.fraction<=1,'MCD support_fraction must be finite and in [0,1]')
    h=ceiling((real(n,dp)+p+1)/2)
    if(fraction>0) h=int(fraction*n)
    call require(h>=1.and.h<=n,'MCD support count must lie between one and n_samples')
    seed=0; if(present(random_state)) seed=random_state
    if(present(state))then
      rng=>state
    else
      call local_rng%seed(seed);rng=>local_rng
    end if
    if(p==1) then
      allocate(result%location(1),result%support(n)); result%support=.false.
      if(h<n) then
        order=numpy_argsort(x(:,1)); sorted=x(order,1)
        widths=sorted(h+1:)-sorted(:n-h);minimum=minval(widths)
        pairs=pack(sorted(h+1:)+sorted(:n-h),widths==minimum)
        result%location(1)=.5_dp*univariate_mean(pairs)
        order=numpy_argsort(abs(x(:,1)-result%location(1))); ids=order(:h); result%support(ids)=.true.
        result%covariance=reshape([univariate_variance(pack(x(:,1),result%support))],[1,1])
      else
        result%location(1)=univariate_mean(x(:,1))
        result%covariance=reshape([univariate_variance(x(:,1))],[1,1]); result%support=.true.
      end if
      precision=inverse_covariance(result%covariance); result%dist=distances(x,result%location,precision)
    else if(n>500) then
      parts=n/300; part_size=n/parts; shuffle=permutation(rng,n)
      h_part=ceiling(part_size*(real(h,dp)/n)); trials=max(10,500/parts)
      allocate(initial(parts*10))
      do j=1,parts
        selection=shuffle((j-1)*part_size+1:j*part_size)
        call select_best(x(selection,:),h_part,rng,trials,10,2,group)
        initial((j-1)*10+1:j*10)=group
      end do
      merged_size=min(1500,n); h_merged=ceiling(merged_size*(real(h,dp)/n))
      keep=1
      if(n>1500) keep=10
      order=permutation(rng,n); selection=order(:merged_size)
      call select_best(x(selection,:),h_merged,rng,0,keep,30,merged,initial)
      if(n<1500) then
        result=merged(1)
        result%support=spread(.false.,1,n); result%dist=spread(0._dp,1,n)
        result%support(selection)=merged(1)%support; result%dist(selection)=merged(1)%dist
      else
        call select_best(x,h,rng,0,1,30,best,merged); result=best(1)
      end if
    else
      call select_best(x,h,rng,30,10,2,initial)
      call select_best(x,h,rng,0,1,30,best,initial); result=best(1)
    end if
    location=result%location; covariance=result%covariance; support=result%support; dist=result%dist
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end subroutine
  subroutine robust_fit(self,x,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(robust_storage), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: raw_dist(:),precision(:,:),corrected(:,:)
    logical :: flags(size(ieee_all)),modes(size(ieee_all))
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call fast_mcd_core(x,self%raw_location_,self%raw_covariance_,self%raw_support_,raw_dist, &
      self%support_fraction,self%random_state,state=random_state)
    self%n_features_in_=size(x,2)
    if(self%assume_centered) then
      self%raw_location_=0
      self%raw_covariance_=empirical_array(pack_rows(x,self%raw_support_),.true.)
      precision=inverse_covariance(self%raw_covariance_)
      raw_dist=distances(x,self%raw_location_,precision)
    end if
    ! Source fit installs raw state, discards the corrected covariance return,
    ! then reweights the corrected distances using these same public methods.
    self%location_=self%raw_location_;self%support_=self%raw_support_;self%dist_=raw_dist
    corrected=self%correct_covariance(x);deallocate(corrected)
    call self%reweight_covariance(x)
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end subroutine
  real(dp) function postprocess_median(values)result(value)
    real(dp),intent(in)::values(:)
    integer,allocatable::order(:)
    integer::n,k
    n=size(values)
    if(n==0)then
      value=ieee_value(0._dp,ieee_quiet_nan);return
    end if
    if(any(ieee_is_nan(values)))then
      value=ieee_value(0._dp,ieee_quiet_nan);return
    end if
    k=n/2+1;order=numpy_argpartition(values,k)
    if(mod(n,2)==1)then
      value=0._dp+values(order(k))
    else
      value=((0._dp+maxval(values(order(:k-1))))+values(order(k)))/2
    end if
  end function
  real(dp) function postprocess_quantile(p,probability)result(value)
    integer,intent(in)::p
    real(dp),intent(in)::probability
    value=ieee_value(0._dp,ieee_quiet_nan)
    if(probability==.5_dp)then
      value=robust_chi2_isf(p,.5_dp)
    else
      value=robust_chi2_isf(p,.025_dp)
    end if
  end function
  function robust_correct_covariance(self,data)result(covariance_corrected)
    class(robust_storage),intent(inout)::self
    real(dp),intent(in)::data(:,:)
    real(dp),allocatable::covariance_corrected(:,:)
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    real(dp)::correction
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%raw_covariance_).and.allocated(self%dist_).and.allocated(self%support_), &
      'MCD raw covariance state is not fitted')
    if(count(self%support_)<size(self%dist_))call require(.not.all(abs(self%raw_covariance_)<=1.e-8_dp), &
      'MCD raw covariance is zero; increase support_fraction')
    correction=postprocess_median(self%dist_)/postprocess_quantile(size(data,2),.5_dp)
    covariance_corrected=self%raw_covariance_*correction
    self%dist_=self%dist_/correction;self%correction_=correction
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end function
  subroutine robust_reweight_covariance(self,data,location,covariance,support)
    class(robust_storage),intent(inout)::self
    real(dp),intent(in)::data(:,:)
    real(dp),allocatable,optional,intent(out)::location(:),covariance(:,:)
    logical,allocatable,optional,intent(out)::support(:)
    real(dp),allocatable::selected(:,:),center(:),estimate(:,:),precision(:,:)
    logical,allocatable::mask(:)
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    integer::p,i,rank
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%dist_),'MCD distance state is not fitted')
    call require(size(self%dist_)==size(data,1),'MCD reweight data and distance lengths differ')
    p=size(data,2);self%reweight_threshold_=postprocess_quantile(p,.975_dp)
    mask=self%dist_<self%reweight_threshold_
    call require(any(mask),'MCD reweighting selected no samples')
    selected=pack_rows(data,mask);allocate(center(p));center=0
    if(.not.self%assume_centered)then
      if(p==1)then
        center(1)=(0._dp+numpy_sum(selected(:,1)))/size(selected,1)
      else
        do i=1,size(selected,1)
          center=center+selected(i,:)
        end do
        center=center/size(selected,1)
      end if
    end if
    estimate=empirical_array(selected,self%assume_centered)
    call check_x(estimate)
    precision=inverse_covariance(estimate,rank)
    self%covariance_=estimate
    if(allocated(self%precision_))deallocate(self%precision_)
    if(self%store_precision)self%precision_=precision
    self%location_=center;self%support_=mask;self%rank_=rank
    self%dist_=distances(data,center,precision)
    if(present(location))location=center
    if(present(covariance))covariance=estimate
    if(present(support))support=mask
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end subroutine
  function pack_rows(x,mask) result(rows)
    real(dp), intent(in) :: x(:,:)
    logical, intent(in) :: mask(:)
    real(dp) :: rows(count(mask),size(x,2))
    integer :: i,indices(count(mask))
    indices=pack([(i,i=1,size(mask))],mask); rows=x(indices,:)
  end function
  subroutine mcd_fit(self,x,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(min_cov_det), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    call robust_fit(self,x,random_state)
  end subroutine
  function get_precision(self) result(precision)
    class(robust_storage), intent(in) :: self
    real(dp), allocatable :: precision(:,:)
    call require(allocated(self%covariance_),'robust covariance estimator is not fitted')
    if(allocated(self%precision_)) then
      precision=self%precision_
    else
      precision=inverse_covariance(self%covariance_)
    end if
  end function
  function mahalanobis(self,x) result(values)
    class(robust_storage), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: values(size(x,1))
    real(dp), allocatable :: precision(:,:)
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    integer::i
    call require(allocated(self%covariance_),'robust covariance estimator is not fitted')
    call check_x(x); call require(size(x,2)==self%n_features_in_,'robust covariance feature count mismatch')
    precision=self%get_precision()
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    do i=1,size(x,1)
      ! EmpiricalCovariance.mahalanobis squares SciPy cdist distances.
      values(i)=scipy_mahalanobis(x(i,:),self%location_,precision)**2
    end do
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end function
  real(dp) function mcd_score(self,x) result(value)
    class(min_cov_det), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: precision(:,:),distance(:)
    real(dp) :: determinant
    distance=self%mahalanobis(x); precision=self%get_precision(); determinant=log_determinant(precision)
    if(determinant==-huge(1._dp)) then
      value=ieee_value(0._dp,ieee_negative_inf)
    else
      value=(determinant-self%n_features_in_*log(2*acos(-1._dp))-sum(distance)/size(distance))/2
    end if
  end function
  real(dp) function error_norm(self,comp_cov,norm,scaling,squared) result(value)
    class(robust_storage), intent(in) :: self
    real(dp), intent(in) :: comp_cov(:,:)
    character(*), optional, intent(in) :: norm
    logical, optional, intent(in) :: scaling,squared
    real(dp), allocatable :: error(:,:),values(:),vectors(:,:)
    character(16) :: kind
    logical :: scale,square
    integer :: p
    call require(allocated(self%covariance_),'robust covariance estimator is not fitted')
    call require(all(shape(comp_cov)==shape(self%covariance_)),'robust covariance comparison shape mismatch')
    call check_x(comp_cov); p=self%n_features_in_; error=comp_cov-self%covariance_
    kind='frobenius'; if(present(norm)) kind=norm
    scale=.true.; if(present(scaling)) scale=scaling
    square=.true.; if(present(squared)) square=squared
    select case(trim(kind))
    case('frobenius'); value=sum(error**2)
    case('spectral')
      allocate(values(p),vectors(p,p)); call symmetric_eigen(matmul(transpose(error),error),values,vectors)
      value=maxval(values)
    case default; call require(.false.,'unknown robust covariance error norm')
    end select
    if(scale) value=value/p
    if(.not.square) value=sqrt(value)
  end function
  subroutine envelope_fit(self,x,random_state)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(elliptic_envelope), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: values(:)
    integer, allocatable :: order(:)
    real(dp) :: position
    integer :: lo,hi
    logical :: flags(size(ieee_all)),modes(size(ieee_all))
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call require(ieee_is_finite(self%contamination),'EllipticEnvelope contamination must be in (0,.5]')
    call require(self%contamination>0.and.self%contamination<=.5_dp,'EllipticEnvelope contamination must be in (0,.5]')
    call robust_fit(self,x,random_state); values=-self%dist_; order=argsort(values)
    position=1+(size(values)-1)*self%contamination; lo=floor(position); hi=ceiling(position)
    self%offset_=values(order(lo))+(position-lo)*(values(order(hi))-values(order(lo)))
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end subroutine
  function envelope_samples(self,x) result(values)
    class(elliptic_envelope), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: values(size(x,1))
    values=-self%mahalanobis(x)
  end function
  function envelope_decision(self,x) result(values)
    class(elliptic_envelope), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: values(size(x,1))
    values=self%score_samples(x)-self%offset_
  end function
  function envelope_predict(self,x) result(labels)
    class(elliptic_envelope), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: labels(size(x,1))
    labels=merge(1,-1,self%decision_function(x)>=0)
  end function
  function envelope_fit_predict(self,x,random_state) result(labels)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    class(elliptic_envelope), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: labels(size(x,1))
    call self%fit(x,random_state); labels=self%predict(x)
  end function
  real(dp) function envelope_score(self,x,y,sample_weight) result(value)
    class(elliptic_envelope), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: y(:)
    real(dp), optional, intent(in) :: sample_weight(:)
    integer :: labels(size(x,1))
    labels=self%predict(x)
    value=accuracy_score(y,labels)
    if(present(sample_weight)) then
      call require(size(sample_weight)==size(y),'EllipticEnvelope score weight shape mismatch')
      call require(all(ieee_is_finite(sample_weight)),'EllipticEnvelope score weights must be finite and nonnegative')
      call require(all(sample_weight>=0),'EllipticEnvelope score weights must be finite and nonnegative')
      call require(sum(sample_weight)>0,'EllipticEnvelope score weights must have positive sum')
      value=sum(sample_weight,mask=labels==y)/sum(sample_weight)
    end if
  end function
end module
