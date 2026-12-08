! Dense full/randomized-SVD sklearn.decomposition.FactorAnalysis and orthogonal rotations.
! See THIRD_PARTY_NOTICES.md for upstream attribution.
module sklearn_factor_analysis
  use sklearn_common
  use sklearn_feature_name_helpers,only:component_feature_names
  use sklearn_probability_linalg,only:probability_product,probability_inverse
  use sklearn_kernel_dispatch,only:kernel_blas_self_product
  use sklearn_determinant,only:fast_logdet
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status, &
    ieee_set_halting_mode,ieee_all
  use sklearn_randomized_svd_core, only: randomized_svd
  use sklearn_legacy_rng, only: legacy_random_state
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_value,ieee_negative_inf
  implicit none
  private
  public :: factor_analysis
  type :: factor_analysis
    integer :: n_components=-1,max_iter=1000,n_iter_=0
    real(dp) :: tol=1.e-2_dp
    character(16) :: rotation='none',svd_method='lapack'
    integer :: iterated_power=3,random_state=0,n_rotation_iter_=0
    logical :: rotation_converged_=.true.
    real(dp), allocatable :: rotation_matrix_(:,:)
    logical :: converged_=.false.
    real(dp), allocatable :: components_(:,:),mean_(:),noise_variance_(:),loglike_(:)
    real(dp), allocatable :: noise_variance_init(:)
  contains
    procedure :: fit=>fa_fit
    procedure :: transform=>fa_transform
    procedure :: fit_transform=>fa_fit_transform
    procedure :: get_covariance=>fa_covariance
    procedure :: get_precision=>fa_precision
    procedure :: score_samples=>fa_score_samples
    procedure :: score=>fa_score
    procedure :: get_feature_names_out=>factoranalysis_names
  end type
contains
  function factoranalysis_names(self,input_features)result(names)
    class(factor_analysis),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    character(:),allocatable::names(:)
    call require(allocated(self%components_),'factoranalysis is not fitted')
    names=component_feature_names('factoranalysis',size(self%components_,2),size(self%components_,1),input_features)
  end function
  subroutine fa_fit(self,x,random_state)
    class(factor_analysis), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp) :: xc(size(x,1),size(x,2)),a(size(x,1),size(x,2))
    real(dp) :: s(size(x,2)),u(size(x,1),size(x,2)),v(size(x,2),size(x,2))
    real(dp) :: variance(size(x,2)),center(size(x,2)),root(size(x,2)),ll,old,constant,unexplained
    real(dp), allocatable :: history(:),rs(:),ru(:,:),rvt(:,:)
    type(legacy_random_state) :: rng
    type(ieee_status_type)::status
    integer :: n,p,k,requested,it,j
    call check_x(x); n=size(x,1); p=size(x,2); requested=self%n_components
    if(requested==-1) requested=p
    call require(requested>=0,'invalid FactorAnalysis n_components')
    k=min(requested,n,p)
    call require(ieee_is_finite(self%tol),'FactorAnalysis tol must be finite')
    call require(self%max_iter>0.and.self%tol>=0,'invalid FactorAnalysis iteration parameters')
    call require(any(self%rotation==[character(16)::'none','varimax','quartimax']),'unsupported FactorAnalysis rotation')
    call require(any(self%svd_method==[character(16)::'lapack','randomized']),'unsupported FactorAnalysis svd_method')
    call require(self%iterated_power>=0,'FactorAnalysis iterated_power must be nonnegative')
    if(.not.present(random_state))call require(self%random_state>=0,'FactorAnalysis random_state must be nonnegative')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    allocate(history(self%max_iter))
    if(.not.present(random_state))call rng%seed(self%random_state)
    self%mean_=sum(x,dim=1)/n; xc=x-spread(self%mean_,1,n)
    ! Source np.var(X) recenters the centered array. Its residual mean can
    ! remain nonzero when the original observations have a large offset.
    center=sum(xc,dim=1)/n
    variance=sum((xc-spread(center,1,n))**2,dim=1)/n
    self%noise_variance_=spread(1._dp,1,p)
    if(allocated(self%noise_variance_init)) then
      call require(size(self%noise_variance_init)==p,'FactorAnalysis noise variance shape mismatch')
      call require(all(ieee_is_finite(self%noise_variance_init)),'FactorAnalysis noise variance must be finite')
      call require(all(self%noise_variance_init>0),'FactorAnalysis noise variance must be positive')
      self%noise_variance_=self%noise_variance_init
    end if
    constant=p*log(2*acos(-1._dp))+requested
    old=ieee_value(0._dp,ieee_negative_inf);self%converged_=.false.
    if(allocated(self%components_)) deallocate(self%components_)
    allocate(self%components_(k,p))
    do it=1,self%max_iter
      root=sqrt(self%noise_variance_)+1.e-12_dp
      a=xc/spread(root*sqrt(real(n,dp)),1,n)
      if(self%svd_method=='randomized') then
        if(present(random_state))then
          call randomized_svd(a,requested,random_state,rs,ru,rvt,n_iter=self%iterated_power,allow_zero=.true.)
        else
          call randomized_svd(a,requested,rng,rs,ru,rvt,n_iter=self%iterated_power,allow_zero=.true.)
        end if
        s=0;s(:k)=rs;v(:,:k)=transpose(rvt)
        unexplained=sum(a*a)-sum(rs*rs)
      else
        call dense_svd(a,s,u,v);unexplained=sum(s(k+1:min(n,p))**2)
      end if
      do j=1,k
        self%components_(j,:)=sqrt(max(s(j)**2-1,0._dp))*v(:,j)*root
      end do
      ! Source retains log(0) and its resulting nonfinite stopping behavior.
      ll=constant+sum(log(s(:k)**2))
      ll=ll+(unexplained+sum(log(self%noise_variance_)))
      ll=ll*(-n/2._dp)
      history(it)=ll; self%n_iter_=it
      if(ll-old<self%tol) then
        self%converged_=.true.; exit
      end if
      old=ll
      self%noise_variance_=max(variance-sum(self%components_**2,dim=1),1.e-12_dp)
    end do
    self%loglike_=history(:self%n_iter_)
    self%n_rotation_iter_=0;self%rotation_converged_=.true.
    if(allocated(self%rotation_matrix_)) deallocate(self%rotation_matrix_)
    allocate(self%rotation_matrix_(k,k));self%rotation_matrix_=0
    do j=1,k
      self%rotation_matrix_(j,j)=1
    end do
    if(self%rotation/='none'.and.k>0) call rotate_components(self)
    call ieee_set_status(status)
  end subroutine
  subroutine rotate_components(self)
    ! sklearn 1.6.1 _factor_analysis.py _ortho_rotation, fixed 100 / 1e-6 controls.
    class(factor_analysis), intent(inout) :: self
    real(dp), allocatable :: loadings(:,:),rotated(:,:),tmp(:,:),matrix(:,:),u(:,:),v(:,:),s(:),candidate(:),best(:)
    real(dp) :: previous,current,norm,best_norm
    integer :: p,k,it,j,i,rank,pass
    loadings=transpose(self%components_);p=size(loadings,1);k=size(loadings,2)
    allocate(u(k,k),v(k,k),s(k),tmp(p,k));previous=0;self%rotation_converged_=.false.
    do it=1,100
      rotated=matmul(loadings,self%rotation_matrix_);tmp=0
      if(self%rotation=='varimax') tmp=rotated*spread(sum(rotated**2,dim=1)/p,1,p)
      matrix=matmul(transpose(loadings),rotated**3-tmp);call dense_svd(matrix,s,u,v)
      ! Native SVD leaves zero singular columns of U empty. Complete those
      ! columns orthogonally so the polar factor remains orthogonal at rank loss.
      rank=count(s>epsilon(1._dp)*k*maxval(s))
      do j=rank+1,k
        best_norm=-1
        do i=1,k
          allocate(candidate(k));candidate=0;candidate(i)=1
          do pass=1,2
            candidate=candidate-matmul(u(:,:j-1),matmul(transpose(u(:,:j-1)),candidate))
          end do
          norm=sum(candidate*candidate)
          if(norm>best_norm) then
            best=candidate;best_norm=norm
          end if
          deallocate(candidate)
        end do
        call require(best_norm>epsilon(1._dp),'FactorAnalysis rotation orthogonal completion failed')
        u(:,j)=best/sqrt(best_norm)
      end do
      self%rotation_matrix_=matmul(u,transpose(v));current=sum(s);self%n_rotation_iter_=it
      if(previous/=0) then
        if(current<previous*(1+1.e-6_dp)) then
          self%rotation_converged_=.true.;exit
        end if
      end if
      previous=current
    end do
    self%components_=transpose(matmul(loadings,self%rotation_matrix_))
  end subroutine
  subroutine check_model(self)
    class(factor_analysis),intent(in)::self
    call require(allocated(self%components_).and.allocated(self%noise_variance_), 'FactorAnalysis is not fitted')
    call require(size(self%components_,2)==size(self%noise_variance_),'FactorAnalysis noise/component width mismatch')
  end subroutine
  function fa_covariance(self) result(cov)
    class(factor_analysis),intent(in)::self
    real(dp),allocatable::cov(:,:)
    type(ieee_status_type)::status
    integer::j
    call check_model(self);call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    cov=kernel_blas_self_product(transpose(self%components_))
    do j=1,size(cov,1)
      cov(j,j)=cov(j,j)+self%noise_variance_(j)
    end do
    call ieee_set_status(status)
  end function
  function fa_precision(self)result(precision)
    class(factor_analysis),intent(in)::self
    real(dp),allocatable::precision(:,:),middle(:,:),weighted(:,:)
    type(ieee_status_type)::status
    integer::p,k,j
    call check_model(self);call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    p=size(self%components_,2);k=size(self%components_,1)
    if(self%n_components==0)then
      allocate(precision(p,p));precision=0
      do j=1,p
        precision(j,j)=1/self%noise_variance_(j)
      end do
    else if(self%n_components==p)then
      precision=probability_inverse(self%get_covariance(),'FactorAnalysis precision',source_order=.true.)
    else
      weighted=self%components_/spread(self%noise_variance_,1,k)
      middle=probability_product(weighted,transpose(self%components_))
      do j=1,k
        middle(j,j)=middle(j,j)+1
      end do
      precision=probability_product(transpose(self%components_), &
        probability_product(probability_inverse(middle,'FactorAnalysis precision',source_order=.true.),self%components_))
      precision=precision/spread(self%noise_variance_,2,p)
      precision=precision/(-spread(self%noise_variance_,1,p))
      do j=1,p
        precision(j,j)=precision(j,j)+1/self%noise_variance_(j)
      end do
    end if
    call ieee_set_status(status)
  end function
  function fa_transform(self,x)result(z)
    class(factor_analysis),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:),weighted(:,:),middle(:,:),centered(:,:)
    type(ieee_status_type)::status
    integer::k,j
    call check_model(self);call require(allocated(self%mean_),'FactorAnalysis is not fitted')
    call check_xy(transpose(x),size(self%mean_));k=size(self%components_,1)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    weighted=self%components_/spread(self%noise_variance_,1,k)
    middle=probability_product(weighted,transpose(self%components_))
    do j=1,k
      middle(j,j)=middle(j,j)+1
    end do
    centered=x-spread(self%mean_,1,size(x,1))
    z=probability_product(probability_product(centered,transpose(weighted)), &
      probability_inverse(middle,'FactorAnalysis transform',source_order=.true.))
    call ieee_set_status(status)
  end function
  function fa_fit_transform(self,x,random_state) result(z)
    class(factor_analysis), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: z(:,:)
    call self%fit(x,random_state); z=self%transform(x)
  end function
  function fa_score_samples(self,x)result(scores)
    class(factor_analysis),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp)::scores(size(x,1))
    real(dp),allocatable::centered(:,:),precision(:,:),projected(:,:)
    type(ieee_status_type)::status
    call check_model(self);call require(allocated(self%mean_),'FactorAnalysis is not fitted')
    call check_xy(transpose(x),size(self%mean_))
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    centered=x-spread(self%mean_,1,size(x,1));precision=self%get_precision()
    projected=probability_product(centered,precision)
    scores=-.5_dp*sum(centered*projected,dim=2)
    scores=scores-.5_dp*(size(x,2)*log(2*acos(-1._dp))-fast_logdet(precision))
    call ieee_set_status(status)
  end function
  real(dp) function fa_score(self,x) result(score)
    class(factor_analysis), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    score=sum(self%score_samples(x))/size(x,1)
    call ieee_set_status(status)
  end function
end module
