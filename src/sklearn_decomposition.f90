module sklearn_decomposition
  use sklearn_nmf_reconstruction,only:nmf_reconstruct
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use sklearn_minibatch_nmf, only: mini_batch_nmf,nmf_initialize_factors
  use sklearn_nmf_mu, only: nmf_mu_solve,nmf_sparse_error
  use sklearn_nmf_sparse_data,only:nmf_prepare_sparse,nmf_sparse_cross
  use sklearn_lda, only: latent_dirichlet_allocation
  use sklearn_dictionary, only: dict_learning,dict_learning_online,dictionary_learning_result, &
    online_dictionary_result,dictionary_callback,online_dictionary_callback, &
    sparse_pca,dictionary_learning,sparse_coder,sparse_encode, &
    mini_batch_dictionary_learning,mini_batch_sparse_pca
  use sklearn_incremental_pca, only: incremental_pca
  use sklearn_fast_ica, only: fast_ica,fastica,fastica_result,fastica_contrast
  use sklearn_common
  use sklearn_pca_product,only:pca_project,pca_product,pca_source_mean
  use sklearn_economy_svd,only:economy_svd_right
  use sklearn_ieee_math,only:ieee_quotient
  use sklearn_feature_name_helpers,only:component_feature_names
  use sklearn_legacy_rng, only: legacy_random_state
  use sklearn_sparse, only: csr_matrix
  use sklearn_randomized_svd_core, only: randomized_svd,qr_basis
  use sklearn_arpack, only: symmetric_arpack
  use sklearn_sparse_moments, only: mean_variance_axis
  use sklearn_logdet_core,only:factor_logdet
  use sklearn_determinant,only:fast_logdet
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_value,ieee_negative_inf,ieee_quiet_nan
  use,intrinsic::ieee_exceptions
  use sklearn_kernel_pca, only: kernel_pca
  use sklearn_factor_analysis, only: factor_analysis
  implicit none
  private
  public :: mini_batch_nmf
  public :: dict_learning,dict_learning_online,dictionary_learning_result,online_dictionary_result
  public :: dictionary_callback,online_dictionary_callback
  public :: mini_batch_dictionary_learning,mini_batch_sparse_pca
  public :: latent_dirichlet_allocation
  public :: sparse_pca,dictionary_learning,sparse_coder,sparse_encode
  public :: incremental_pca
  public :: fast_ica,pca, truncated_svd, nmf, kernel_pca, factor_analysis
  public :: fastica,fastica_result,fastica_contrast
  public :: non_negative_factorization
  interface non_negative_factorization
    module procedure non_negative_factorization_dense,non_negative_factorization_sparse
  end interface
  abstract interface
    subroutine svd_vector_operator(x,y)
      import dp
      real(dp),intent(in)::x(:)
      real(dp),intent(out)::y(:)
    end subroutine
  end interface
  type :: pca
    integer :: n_components=0,n_samples_=0,n_components_=0,n_features_in_=0
    character(16) :: dimension_mode='count',svd_solver='full',fit_svd_solver_='full'
    character(8) :: power_iteration_normalizer='auto'
    integer :: iterated_power=-1,n_oversamples=10,random_state=0
    real(dp) :: variance_fraction=.95_dp,tol=0
    real(dp), allocatable :: mle_log_likelihood_(:)
    logical :: whiten=.false.
    real(dp), allocatable :: components_(:,:),mean_(:),explained_variance_(:)
    real(dp), allocatable :: explained_variance_ratio_(:),singular_values_(:)
    real(dp) :: noise_variance_=0
  contains
    procedure,private :: fit_dense=>pca_fit,fit_sparse=>pca_fit_sparse
    procedure,private :: fit_csc=>pca_fit_csc
    generic :: fit=>fit_dense,fit_sparse,fit_csc
    procedure,private :: transform_dense=>pca_transform,transform_sparse=>pca_transform_sparse
    procedure,private :: transform_csc=>pca_transform_csc
    generic :: transform=>transform_dense,transform_sparse,transform_csc
    procedure,private :: inverse_dense=>pca_inverse,inverse_sparse=>pca_inverse_sparse
    procedure,private :: inverse_csc=>pca_inverse_csc
    generic :: inverse_transform=>inverse_dense,inverse_sparse,inverse_csc
    procedure,private :: fit_transform_dense=>pca_fit_transform,fit_transform_sparse=>pca_fit_transform_sparse
    procedure,private :: fit_transform_csc=>pca_fit_transform_csc
    generic :: fit_transform=>fit_transform_dense,fit_transform_sparse,fit_transform_csc
    procedure :: get_covariance=>pca_covariance
    procedure :: get_precision=>pca_precision
    procedure :: score_samples=>pca_score_samples
    procedure :: score=>pca_score
    procedure :: get_feature_names_out=>pca_names
  end type
  type :: truncated_svd
    integer :: n_components=2,n_components_=0,n_features_in_=0,n_iter=5,n_oversamples=10,random_state=0
    character(16) :: algorithm='full'
    real(dp) :: tol=0
    character(8) :: power_iteration_normalizer='auto'
    real(dp), allocatable :: components_(:,:),singular_values_(:),explained_variance_(:)
    real(dp), allocatable :: explained_variance_ratio_(:)
  contains
    procedure, private :: fit_dense=>svd_fit,fit_sparse=>svd_fit_sparse
    procedure,private :: fit_csc=>svd_fit_csc
    generic :: fit=>fit_dense,fit_sparse,fit_csc
    procedure, private :: transform_dense=>svd_transform,transform_sparse=>svd_transform_sparse
    procedure,private :: transform_csc=>svd_transform_csc
    generic :: transform=>transform_dense,transform_sparse,transform_csc
    procedure :: inverse_transform=>svd_inverse
    procedure, private :: fit_transform_dense=>svd_fit_transform,fit_transform_sparse=>svd_fit_transform_sparse
    procedure,private :: fit_transform_csc=>svd_fit_transform_csc
    generic :: fit_transform=>fit_transform_dense,fit_transform_sparse,fit_transform_csc
    procedure :: get_feature_names_out=>svd_names
  end type
  type :: nmf
    integer :: n_components=2,max_iter=1000,n_iter_=0,random_state=0,n_components_=0,n_features_in_=0
    real(dp) :: tol=1.e-6_dp,reconstruction_err_=0,alpha_w=0,alpha_h=-1,l1_ratio=0
    real(dp) :: cd_violation_=0,cd_initial_violation_=0
    real(dp) :: beta_loss=2,mu_initial_error_=0,mu_error_=0,mu_previous_error_=0
    logical :: converged_=.false.,shuffle=.false.
    character(8) :: solver='mu',init='auto'
    real(dp), allocatable :: components_(:,:)
  contains
    procedure,private :: fit_dense=>nmf_fit,fit_sparse=>nmf_fit_sparse
    generic :: fit=>fit_dense,fit_sparse
    procedure,private :: fit_transform_dense=>nmf_fit_transform,fit_transform_sparse=>nmf_fit_transform_sparse
    generic :: fit_transform=>fit_transform_dense,fit_transform_sparse
    procedure,private :: transform_dense=>nmf_transform,transform_sparse=>nmf_transform_sparse
    generic :: transform=>transform_dense,transform_sparse
    procedure,private::inverse_r1=>nmf_inverse_r1
    procedure,private::inverse_r2=>nmf_inverse_r2
    procedure,private::inverse_r3=>nmf_inverse_r3
    procedure,private::inverse_r4=>nmf_inverse_r4
    procedure,private::inverse_r5=>nmf_inverse_r5
    procedure,private::inverse_r6=>nmf_inverse_r6
    procedure,private::inverse_r7=>nmf_inverse_r7
    procedure,private::inverse_r8=>nmf_inverse_r8
    procedure,private::inverse_r9=>nmf_inverse_r9
    procedure,private::inverse_r10=>nmf_inverse_r10
    procedure,private::inverse_r11=>nmf_inverse_r11
    procedure,private::inverse_r12=>nmf_inverse_r12
    procedure,private::inverse_r13=>nmf_inverse_r13
    procedure,private::inverse_r14=>nmf_inverse_r14
    procedure,private::inverse_r15=>nmf_inverse_r15
    procedure,private::inverse_csr=>nmf_inverse_csr,inverse_csc=>nmf_inverse_csc
    generic::inverse_transform=>inverse_r1,inverse_r2,inverse_r3,inverse_r4,inverse_r5,inverse_r6, &
      inverse_r7,inverse_r8,inverse_r9,inverse_r10,inverse_r11,inverse_r12,inverse_r13,inverse_r14,inverse_r15,inverse_csr,inverse_csc
    procedure :: get_feature_names_out=>nmf_names
  end type
contains
  function decomposition_csc_rows(x)result(rows)
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::rows
    call x%validate()
    ! check_array validates the entire data buffer, not just indptr(end).
    call require(all(ieee_is_finite(x%data)),'CSC decomposition data must be finite')
    rows=csr_from_csc(x)
  end function
  ! CSC inputs retain ownership and use the established sparse numerical path.
  ! Conversion uses only active compressed entries and never forms dense X.
  subroutine pca_fit_csc(self,x,random_state)
    class(pca),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix)::rows
    rows=decomposition_csc_rows(x);call pca_fit_sparse(self,rows,random_state)
  end subroutine
  function pca_fit_transform_csc(self,x,random_state)result(z)
    class(pca),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix)::rows
    real(dp),allocatable::z(:,:)
    rows=decomposition_csc_rows(x);z=pca_fit_transform_sparse(self,rows,random_state)
  end function
  function pca_transform_csc(self,x)result(z)
    class(pca),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::rows
    real(dp),allocatable::z(:,:)
    rows=decomposition_csc_rows(x);z=pca_transform_sparse(self,rows)
  end function
  function pca_inverse_csc(self,z)result(x)
    class(pca),intent(in)::self
    type(csc_matrix),intent(in)::z
    type(csr_matrix)::rows
    real(dp),allocatable::x(:,:)
    rows=decomposition_csc_rows(z);x=pca_inverse_sparse(self,rows)
  end function
  subroutine svd_fit_csc(self,x)
    class(truncated_svd),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::rows
    rows=decomposition_csc_rows(x);call svd_fit_sparse(self,rows)
    call svd_csc_ratio(self,x)
  end subroutine
  function svd_fit_transform_csc(self,x)result(z)
    class(truncated_svd),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::rows
    real(dp),allocatable::z(:,:)
    rows=decomposition_csc_rows(x);z=svd_fit_transform_sparse(self,rows)
    call svd_csc_ratio(self,x)
  end function
  function svd_transform_csc(self,x)result(z)
    class(truncated_svd),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::rows
    real(dp),allocatable::z(:,:)
    rows=decomposition_csc_rows(x);z=svd_transform_sparse(self,rows)
  end function
  subroutine svd_csc_ratio(self,x)
    class(truncated_svd),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::means(:),variance(:)
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.);call ieee_set_flag(ieee_all,.false.)
    ! Source uses raw CSC moments, including uncoalesced duplicate entries.
    call mean_variance_axis(x,0,means,variance)
    self%explained_variance_ratio_=self%explained_variance_/sum(variance)
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end subroutine
  function nmf_names(self,input_features)result(names)
    class(nmf),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    character(:),allocatable::names(:)
    call require(allocated(self%components_),'nmf has no fitted components/dictionary')
    names=component_feature_names('nmf',self%n_features_in_,size(self%components_,1),input_features)
  end function
  function pca_names(self,input_features)result(names)
    class(pca),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    character(:),allocatable::names(:)
    call require(allocated(self%components_),'PCA is not fitted')
    names=component_feature_names('pca',self%n_features_in_,size(self%components_,1),input_features)
  end function

  function svd_names(self,input_features)result(names)
    class(truncated_svd),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    character(:),allocatable::names(:)
    call require(allocated(self%components_),'TruncatedSVD is not fitted')
    names=component_feature_names('truncatedsvd',self%n_features_in_,size(self%components_,1),input_features)
  end function

  ! sklearn 1.6.1 decomposition._nmf.non_negative_factorization (BSD-3-Clause).
  ! See THIRD_PARTY_NOTICES.md. Inputs are preserved; outputs own their storage.
  subroutine non_negative_factorization_dense(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle)
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable, intent(out) :: w(:,:),h(:,:)
    integer, intent(out) :: n_iter
    integer, optional, intent(in) :: n_components,max_iter,random_state
    real(dp), optional, intent(in) :: w0(:,:),h0(:,:),beta_loss,tol,alpha_w,alpha_h,l1_ratio
    character(*), optional, intent(in) :: init,solver
    logical, optional, intent(in) :: update_h,shuffle
    type(nmf) :: model
    logical :: fit_h
    integer :: k
    model%n_components=0;model%solver='cd';model%max_iter=200;model%tol=1.e-4_dp
    if(present(n_components)) model%n_components=n_components
    if(present(max_iter)) model%max_iter=max_iter
    if(present(random_state)) model%random_state=random_state
    if(present(beta_loss)) model%beta_loss=beta_loss
    if(present(tol)) model%tol=tol
    if(present(alpha_w)) model%alpha_w=alpha_w
    if(present(alpha_h)) model%alpha_h=alpha_h
    if(present(l1_ratio)) model%l1_ratio=l1_ratio
    if(present(shuffle)) model%shuffle=shuffle
    if(present(init)) then
      call require(any(init==[character(8)::'auto','random','custom','nndsvd','nndsvda','nndsvdar']), &
        'unknown NMF initializer')
      model%init=init
    end if
    if(present(solver)) then
      call require(solver=='cd'.or.solver=='mu','unknown NMF solver')
      model%solver=solver
    end if
    call nmf_controls(model)
    fit_h=.true.;if(present(update_h)) fit_h=update_h
    if(fit_h) then
      w=model%fit_transform(x,w0,h0);h=model%components_;n_iter=model%n_iter_
    else
      call require(present(h0),'NMF fixed factorization requires H')
      k=model%n_components;if(k==0) k=size(h0,1)
      call require(k>0,'NMF component count must be positive')
      call require(all(shape(h0)==[k,size(x,2)]),'NMF fixed H shape mismatch')
      model%n_components_=k;model%n_features_in_=size(x,2);model%components_=h0
      ! As in sklearn, W is initialized by the solver even when W0 was supplied.
      w=nmf_factor_transform(model,x,n_iter);h=model%components_
    end if
  end subroutine
  subroutine non_negative_factorization_sparse(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle)
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable, intent(out) :: w(:,:),h(:,:)
    integer, intent(out) :: n_iter
    integer, optional, intent(in) :: n_components,max_iter,random_state
    real(dp), optional, intent(in) :: w0(:,:),h0(:,:),beta_loss,tol,alpha_w,alpha_h,l1_ratio
    character(*), optional, intent(in) :: init,solver
    logical, optional, intent(in) :: update_h,shuffle
    type(nmf) :: model
    type(csr_matrix)::prepared
    logical :: fit_h
    integer :: k
    model%n_components=0;model%solver='cd';model%max_iter=200;model%tol=1.e-4_dp
    if(present(n_components)) model%n_components=n_components
    if(present(max_iter)) model%max_iter=max_iter
    if(present(random_state)) model%random_state=random_state
    if(present(beta_loss)) model%beta_loss=beta_loss
    if(present(tol)) model%tol=tol
    if(present(alpha_w)) model%alpha_w=alpha_w
    if(present(alpha_h)) model%alpha_h=alpha_h
    if(present(l1_ratio)) model%l1_ratio=l1_ratio
    if(present(shuffle)) model%shuffle=shuffle
    if(present(init)) then
      call require(any(init==[character(8)::'auto','random','custom','nndsvd','nndsvda','nndsvdar']), &
        'unknown NMF initializer')
      model%init=init
    end if
    if(present(solver)) then
      call require(solver=='cd'.or.solver=='mu','unknown NMF solver')
      model%solver=solver
    end if
    call nmf_controls(model)
    fit_h=.true.;if(present(update_h)) fit_h=update_h
    if(fit_h) then
      w=model%fit_transform(x,w0,h0);h=model%components_;n_iter=model%n_iter_
    else
      call require(present(h0),'NMF fixed factorization requires H')
      k=model%n_components;if(k==0) k=size(h0,1)
      call require(k>0,'NMF component count must be positive')
      call require(all(shape(h0)==[k,x%n_cols]),'NMF fixed H shape mismatch')
      model%n_components_=k;model%n_features_in_=x%n_cols;model%components_=h0
      ! As in sklearn, W is initialized by the solver even when W0 was supplied.
      prepared=nmf_prepare_sparse(x,model%beta_loss,model%solver)
      w=nmf_factor_transform_sparse(model,prepared,n_iter);h=model%components_
    end if
  end subroutine
  subroutine oriented_eigen(gram,values,vectors)
    real(dp), intent(in) :: gram(:,:)
    real(dp), intent(out) :: values(:),vectors(:,:)
    integer :: j,k
    call symmetric_eigen(gram,values,vectors); values=max(values,0._dp)
    do j=1,size(values)
      k=maxloc(abs(vectors(:,j)),dim=1)
      if(vectors(k,j)<0) vectors(:,j)=-vectors(:,j)
    end do
  end subroutine
  subroutine pca_fit(self,x,random_state)
    class(pca), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    call pca_fit_core(self,x,random_state=random_state)
  end subroutine
  subroutine pca_fit_core(self,x,fit_transformed,random_state)
    class(pca), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable, optional, intent(out) :: fit_transformed(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: centered(:,:),u(:,:),values(:),vectors(:,:),singular(:),gram(:,:),rs(:),vt(:,:)
    type(legacy_random_state) :: rng
    real(dp) :: total,cumulative
    integer :: k,n,p,j,r,spectrum_size,index
    if(self%svd_solver=='arpack')then
      call pca_arpack_core(self,x=x,fit_transformed=fit_transformed,random_state=random_state);return
    end if
    call require(ieee_is_finite(self%tol),'PCA tol must be finite')
    call require(self%tol>=0,'PCA tol must be nonnegative')
    call check_x(x);n=size(x,1);p=size(x,2);self%n_samples_=n;self%n_features_in_=p;r=min(n,p)
    call require(n>=1,'PCA requires at least one sample')
    call require(any(self%dimension_mode==[character(16)::'count','variance','mle','zero']),'unsupported PCA dimension_mode')
    call require(any(self%svd_solver==[character(16)::'full','randomized','covariance_eigh','auto']),'unsupported PCA svd_solver')
    call require(self%iterated_power>=-1,'PCA iterated_power must be >= -1 (automatic)')
    call require(self%n_oversamples>0,'PCA n_oversamples must be positive')
    if(.not.present(random_state))call require(self%random_state>=0,'PCA random_state must be nonnegative')
    call require(any(self%power_iteration_normalizer==[character(8)::'auto','none','LU','QR']), &
      'unsupported PCA power_iteration_normalizer')
    k=self%n_components;if(k==0) k=r
    if(self%dimension_mode=='count') then
      call require(k>0.and.k<=r,'invalid PCA n_components')
    else if(self%dimension_mode=='variance') then
      call require(ieee_is_finite(self%variance_fraction),'PCA variance_fraction must be finite')
      call require(self%variance_fraction>0.and.self%variance_fraction<1,'PCA variance_fraction must be in (0,1)')
    else if(self%dimension_mode=='mle') then
      call require(n>=p,'PCA MLE requires samples >= features')
    else
      k=0
    end if
    self%fit_svd_solver_=self%svd_solver
    if(self%svd_solver=='auto') then
      if(p<=1000.and.int(n,int64)>=10_int64*p) then
        self%fit_svd_solver_='covariance_eigh'
      else if(max(n,p)<=500.or.self%dimension_mode=='mle') then
        self%fit_svd_solver_='full'
      else if(self%dimension_mode=='count'.and.k>=1.and.k<.8_dp*r) then
        self%fit_svd_solver_='randomized'
      else
        self%fit_svd_solver_='full'
      end if
    end if
    call require(n>1.or.self%fit_svd_solver_=='full','PCA non-full solvers require at least two samples')
    if(self%fit_svd_solver_=='randomized') call require(self%dimension_mode=='count', &
      'PCA randomized solver requires a positive integer component count')
    if(allocated(self%mle_log_likelihood_)) deallocate(self%mle_log_likelihood_)
    self%mean_=pca_source_mean(x)
    spectrum_size=r
    select case(self%fit_svd_solver_)
    case('full')
      centered=x-spread(self%mean_,1,n)
      call economy_svd_right(centered,singular,vt,u)
      ! Source PCA fixes signs using right singular vectors for both factors.
      do j=1,r
        index=maxloc(abs(vt(j,:)),dim=1)
        if(vt(j,index)>=0)cycle
        vt(j,:)=-vt(j,:);u(:,j)=-u(:,j)
      end do
      vectors=transpose(vt)
      if(n==1)then
        values=singular*ieee_value(0._dp,ieee_quiet_nan);total=0
      else
        values=singular**2/(n-1);total=sum(values)
      end if
    case('covariance_eigh')
      allocate(values(p),vectors(p,p))
      gram=(matmul(transpose(x),x)-n*spread(self%mean_,2,p)*spread(self%mean_,1,p))/(n-1)
      call oriented_eigen(gram,values,vectors);singular=sqrt(values*real(n-1,dp));total=sum(values);spectrum_size=p
    case('randomized')
      call require(k<=huge(k)-self%n_oversamples,'PCA randomized sample dimension exceeds integer capacity')
      centered=x-spread(self%mean_,1,n)
      if(present(random_state))then
        rng=random_state
      else
        call rng%seed(self%random_state)
      end if
      if(self%iterated_power==-1) then
        call randomized_svd(centered,k,rng,rs,u,vt,n_oversamples=self%n_oversamples, &
          power_iteration_normalizer=self%power_iteration_normalizer,flip_sign=.false.)
      else
        call randomized_svd(centered,k,rng,rs,u,vt,n_iter=self%iterated_power,n_oversamples=self%n_oversamples, &
          power_iteration_normalizer=self%power_iteration_normalizer,flip_sign=.false.)
      end if
      if(present(random_state))random_state=rng
      ! The thin native SVD omits zero-singular left vectors. Complete only
      ! this PCA caller's null bases, leaving previous core consumers unchanged.
      call pca_complete_columns(u);gram=transpose(vt);call pca_complete_columns(gram);vt=transpose(gram)
      do j=1,k
        index=maxloc(abs(vt(j,:)),dim=1)
        if(vt(j,index)>=0) cycle
        vt(j,:)=-vt(j,:);u(:,j)=-u(:,j)
      end do
      vectors=transpose(vt);singular=rs;values=rs**2/(n-1);total=sum(centered**2)/(n-1)
    end select
    select case(self%dimension_mode)
    case('variance')
      k=1
      if(total>0) then
        cumulative=0;k=r
        do j=1,r
          cumulative=cumulative+values(j)/total
          if(cumulative>self%variance_fraction) then
            k=j;exit
          end if
        end do
      end if
    case('mle')
      allocate(self%mle_log_likelihood_(p));self%mle_log_likelihood_=ieee_value(0._dp,ieee_negative_inf)
      do j=1,p-1
        self%mle_log_likelihood_(j+1)=pca_rank_likelihood(values,j,n)
      end do
      k=maxloc(self%mle_log_likelihood_,dim=1)-1
    case('zero');k=0
    end select
    self%n_components_=k;self%singular_values_=singular(:k)
    self%components_=transpose(vectors(:,:k));self%explained_variance_=values(:k)
    self%explained_variance_ratio_=values(:k)*0
    if(total>0)then
      self%explained_variance_ratio_=values(:k)/total
    else
      self%explained_variance_ratio_=ieee_value(0._dp,ieee_quiet_nan)
    end if
    self%noise_variance_=0
    if(k<r) then
      if(self%fit_svd_solver_=='randomized') then
        self%noise_variance_=(total-sum(values(:k)))/(r-k)
      else
        self%noise_variance_=sum(values(k+1:spectrum_size))/(spectrum_size-k)
      end if
    end if
    if(present(fit_transformed)) then
      if(self%fit_svd_solver_=='randomized'.or.self%fit_svd_solver_=='full') then
        if(self%whiten) then
          fit_transformed=u(:,:k)*sqrt(real(n-1,dp))
        else
          fit_transformed=u(:,:k)*spread(singular(:k),1,n)
        end if
      else
        fit_transformed=self%transform(x)
      end if
    end if
  end subroutine
  ! sklearn 1.6.1 _pca.py sparse solver dispatch and implicit centering.
  subroutine pca_sparse_controls(self,x,borrowed)
    class(pca),intent(in)::self
    type(csr_matrix),intent(in)::x
    logical,intent(in)::borrowed
    call x%validate()
    call require(x%n_rows>1.and.x%n_cols>0,'PCA requires at least two samples and one feature')
    call require(all(ieee_is_finite(x%data)),'PCA sparse input contains NaN or infinity')
    call require(any(self%svd_solver==[character(16)::'auto','arpack','covariance_eigh']), &
      'PCA sparse input requires auto, arpack or covariance_eigh')
    call require(ieee_is_finite(self%tol),'PCA tol must be finite')
    call require(self%tol>=0,'PCA tol must be nonnegative')
    call require(self%iterated_power>=-1,'PCA iterated_power must be >= -1 (automatic)')
    call require(self%n_oversamples>0,'PCA n_oversamples must be positive')
    if(.not.borrowed)call require(self%random_state>=0,'PCA random_state must be nonnegative')
    call require(any(self%power_iteration_normalizer==[character(8)::'auto','none','LU','QR']), &
      'unsupported PCA power_iteration_normalizer')
  end subroutine
  subroutine pca_fit_sparse(self,x,random_state)
    class(pca),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    call pca_sparse_core(self,x,random_state=random_state)
  end subroutine
  function pca_fit_transform_sparse(self,x,random_state)result(z)
    class(pca),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),allocatable::z(:,:)
    call pca_sparse_core(self,x,z,random_state)
  end function
  subroutine pca_sparse_core(self,x,fit_transformed,random_state)
    class(pca),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable,optional,intent(out)::fit_transformed(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.);call ieee_set_flag(ieee_all,.false.)
    call pca_sparse_controls(self,x,present(random_state))
    if(self%svd_solver=='covariance_eigh')then
      call pca_covariance_sparse(self,x)
      if(present(fit_transformed))fit_transformed=self%transform(x)
    else
      call pca_arpack_core(self,sparse_x=x,fit_transformed=fit_transformed,random_state=random_state)
    end if
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end subroutine
  subroutine pca_covariance_sparse(self,x)
    class(pca),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::gram(:,:),values(:),vectors(:,:)
    real(dp)::total,cumulative,unit
    integer::n,p,r,k,i,j,a,b
    n=x%n_rows;p=x%n_cols;r=min(n,p)
    call require(int(p,int64)*p<=huge(0),'PCA covariance workspace exceeds native index range')
    call require(any(self%dimension_mode==[character(16)::'count','variance','mle','zero']), &
      'unsupported PCA dimension_mode')
    k=self%n_components;if(k==0)k=r
    select case(self%dimension_mode)
    case('count');call require(k>0.and.k<=r,'invalid PCA n_components')
    case('variance')
      call require(ieee_is_finite(self%variance_fraction),'PCA variance_fraction must be finite')
      call require(self%variance_fraction>0.and.self%variance_fraction<1,'PCA variance_fraction must be in (0,1)')
    case('mle');call require(n>=p,'PCA MLE requires samples >= features')
    case('zero');k=0
    end select
    self%n_samples_=n;self%n_features_in_=p;self%fit_svd_solver_='covariance_eigh'
    if(allocated(self%mle_log_likelihood_))deallocate(self%mle_log_likelihood_)
    if(allocated(self%mean_))deallocate(self%mean_)
    allocate(self%mean_(p),gram(p,p),values(p),vectors(p,p));self%mean_=0;gram=0;unit=1._dp/n
    ! scipy sparse mean scales stored entries before accumulating columns.
    ! All stored-entry pairs contribute, including duplicate columns and zeros.
    do i=1,n
      do a=x%indptr(i),x%indptr(i+1)-1
        j=x%indices(a);self%mean_(j)=self%mean_(j)+unit*x%data(a)
        do b=x%indptr(i),x%indptr(i+1)-1
          gram(j,x%indices(b))=gram(j,x%indices(b))+x%data(a)*x%data(b)
        end do
      end do
    end do
    gram=(gram-n*spread(self%mean_,2,p)*spread(self%mean_,1,p))/(n-1)
    call require(all(ieee_is_finite(gram)),'PCA covariance contains nonfinite values')
    call oriented_eigen(gram,values,vectors);total=sum(values)
    select case(self%dimension_mode)
    case('variance')
      k=1
      if(total>0)then
        cumulative=0;k=r
        do j=1,r
          cumulative=cumulative+values(j)/total
          if(cumulative>self%variance_fraction)then
            k=j;exit
          end if
        end do
      end if
    case('mle')
      allocate(self%mle_log_likelihood_(p));self%mle_log_likelihood_=ieee_value(0._dp,ieee_negative_inf)
      do j=1,p-1
        self%mle_log_likelihood_(j+1)=pca_rank_likelihood(values,j,n)
      end do
      k=maxloc(self%mle_log_likelihood_,dim=1)-1
    end select
    self%n_components_=k;self%components_=transpose(vectors(:,:k))
    self%explained_variance_=values(:k);self%singular_values_=sqrt(values(:k)*real(n-1,dp))
    self%explained_variance_ratio_=values(:k)*0
    if(total>0)then
      self%explained_variance_ratio_=values(:k)/total
    else
      self%explained_variance_ratio_=ieee_value(0._dp,ieee_quiet_nan)
    end if
    self%noise_variance_=0
    if(k<r)self%noise_variance_=sum(values(k+1:))/(p-k)
  end subroutine
  subroutine arpack_svd_factors(n,p,k,seed,tol,forward,backward,left,singular,vt,info,random_state)
    ! scipy 1.15.3 _svds.py: smaller normal operator, QR and posterior SVD.
    integer,intent(in)::n,p,k,seed
    real(dp),intent(in)::tol
    procedure(svd_vector_operator)::forward,backward
    real(dp),allocatable,intent(out)::left(:,:),singular(:),vt(:,:)
    integer,intent(out)::info
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),allocatable::initial(:),values(:),basis(:,:),av(:,:),u(:,:),small_v(:,:),right(:,:),rows(:),columns(:)
    type(legacy_random_state)::rng
    integer::q,i,index
    q=min(n,p)
    call require(int(max(n,p),int64)*k<=huge(0),'ARPACK thin SVD workspace exceeds native index range')
    allocate(initial(q),rows(n),columns(p))
    if(present(random_state))then
      rng=random_state
    else
      call rng%seed(seed)
    end if
    do i=1,q
      initial(i)=2*rng%uniform()-1
    end do
    if(present(random_state))random_state=rng
    call symmetric_arpack(q,k,normal_operator,initial,values,basis,tol**2,info)
    if(info/=0)return
    basis=qr_basis(basis,source_reflector=.true.)
    allocate(av(max(n,p),k),u(max(n,p),k),small_v(k,k),singular(k))
    do i=1,k
      if(n>=p)then
        call forward(basis(:,i),av(:,i))
      else
        call backward(basis(:,i),av(:,i))
      end if
    end do
    call dense_svd(av,singular,u,small_v);call pca_complete_thin_left(u)
    if(n>=p)then
      left=u;right=matmul(basis,small_v)
    else
      left=matmul(basis,small_v);right=u
    end if
    do i=1,k
      index=maxloc(abs(right(:,i)),dim=1)
      if(right(index,i)<0)then
        right(:,i)=-right(:,i);left(:,i)=-left(:,i)
      end if
    end do
    vt=transpose(right)
  contains
    subroutine normal_operator(input,output)
      real(dp),intent(in)::input(:)
      real(dp),intent(out)::output(:)
      if(n>=p)then
        call forward(input,rows);call backward(rows,output)
      else
        call backward(input,columns);call forward(columns,output)
      end if
    end subroutine
  end subroutine
  subroutine pca_arpack_core(self,x,sparse_x,fit_transformed,random_state)
    class(pca),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::sparse_x
    real(dp),allocatable,optional,intent(out)::fit_transformed(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),allocatable::centered(:,:),variance(:),singular(:),left(:,:),vt(:,:)
    real(dp)::total
    integer::n,p,q,k,info
    character(96)::message
    if(present(sparse_x))then
      n=sparse_x%n_rows;p=sparse_x%n_cols
    else
      call check_x(x);n=size(x,1);p=size(x,2)
    end if
    q=min(n,p);k=self%n_components;if(k==0)k=q-1
    call require(self%dimension_mode=='count','PCA ARPACK requires positive integer component count')
    call require(k>0.and.k<q,'PCA ARPACK requires 0 < n_components < min(samples,features)')
    call require(ieee_is_finite(self%tol),'PCA tol must be finite')
    call require(self%tol>=0,'PCA tol must be nonnegative')
    if(.not.present(random_state))call require(self%random_state>=0,'PCA random_state must be nonnegative')
    call require(self%iterated_power>=-1,'PCA iterated_power must be >= -1 (automatic)')
    call require(self%n_oversamples>0,'PCA n_oversamples must be positive')
    call require(any(self%power_iteration_normalizer==[character(8)::'auto','none','LU','QR']), &
      'unsupported PCA power_iteration_normalizer')
    if(allocated(self%mle_log_likelihood_))deallocate(self%mle_log_likelihood_)
    if(present(sparse_x))then
      call mean_variance_axis(sparse_x,0,self%mean_,variance)
      total=sum(variance)*real(n,dp)/real(n-1,dp)
    else
      self%mean_=sum(x,dim=1)/n;centered=x-spread(self%mean_,1,n)
      total=sum(centered**2)/(n-1)
    end if
    call arpack_svd_factors(n,p,k,self%random_state,self%tol,forward,backward,left,singular,vt,info,random_state)
    write(message,'(A,I0)')'PCA ARPACK iteration/extraction failed with info=',info
    call require(info==0,trim(message))
    self%n_samples_=n;self%n_features_in_=p;self%n_components_=k;self%fit_svd_solver_='arpack'
    self%components_=vt;self%singular_values_=singular
    self%explained_variance_=singular**2/real(n-1,dp)
    self%explained_variance_ratio_=self%explained_variance_/total
    self%noise_variance_=(total-sum(self%explained_variance_))/(q-k)
    if(present(fit_transformed))then
      if(self%whiten)then
        fit_transformed=left*sqrt(real(n-1,dp))
      else
        fit_transformed=left*spread(singular,1,n)
      end if
    end if
  contains
    subroutine forward(input,output)
      real(dp),intent(in)::input(:)
      real(dp),intent(out)::output(:)
      integer::row,entry
      if(present(sparse_x))then
        output=0
        do row=1,n
          do entry=sparse_x%indptr(row),sparse_x%indptr(row+1)-1
            output(row)=output(row)+sparse_x%data(entry)*input(sparse_x%indices(entry))
          end do
        end do
        output=output-dot_product(self%mean_,input)
      else
        output=matmul(centered,input)
      end if
    end subroutine
    subroutine backward(input,output)
      real(dp),intent(in)::input(:)
      real(dp),intent(out)::output(:)
      integer::row,entry,col
      if(present(sparse_x))then
        output=0
        do row=1,n
          do entry=sparse_x%indptr(row),sparse_x%indptr(row+1)-1
            col=sparse_x%indices(entry);output(col)=output(col)+sparse_x%data(entry)*input(row)
          end do
        end do
        output=output-self%mean_*sum(input)
      else
        output=matmul(transpose(centered),input)
      end if
    end subroutine
  end subroutine
  function pca_transform_sparse(self,x)result(z)
    class(pca),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::z(:,:)
    call require(allocated(self%components_),'PCA is not fitted')
    call x%validate();call require(x%n_rows>0.and.x%n_cols==size(self%mean_),'PCA sparse query shape mismatch')
    call require(all(ieee_is_finite(x%data)),'PCA sparse query contains NaN or infinity')
    z=x%matmul(transpose(self%components_))
    z=z-spread(matmul(self%mean_,transpose(self%components_)),1,x%n_rows)
    if(self%whiten)z=z/spread(max(sqrt(self%explained_variance_),epsilon(1._dp)),1,x%n_rows)
  end function
  subroutine pca_complete_thin_left(a)
    ! A zero singular value leaves a native SVD left column unset. Complete
    ! an orthonormal thin basis without scanning n full canonical vectors.
    ! For fixed component count this costs linear storage and row work.
    real(dp),intent(inout)::a(:,:)
    real(dp),allocatable::norms(:),candidate(:)
    real(dp)::length
    integer::j,index,pass
    allocate(norms(size(a,1)),candidate(size(a,1)))
    do j=1,size(a,2)
      if(sum(a(:,j)**2)>0)cycle
      norms=1-sum(a(:,:j-1)**2,dim=2);index=maxloc(norms,dim=1)
      candidate=0;candidate(index)=1
      do pass=1,2
        candidate=candidate-matmul(a(:,:j-1),matmul(transpose(a(:,:j-1)),candidate))
      end do
      length=sqrt(sum(candidate*candidate))
      call require(length>epsilon(1._dp),'PCA thin null basis completion failed')
      a(:,j)=candidate/length
    end do
  end subroutine
  subroutine pca_complete_columns(a)
    real(dp), intent(inout) :: a(:,:)
    real(dp), allocatable :: candidate(:),best(:)
    real(dp) :: norm,best_norm
    integer :: i,j,pass
    do j=1,size(a,2)
      if(sum(a(:,j)**2)>0) cycle
      best_norm=-1
      do i=1,size(a,1)
        allocate(candidate(size(a,1)));candidate=0;candidate(i)=1
        do pass=1,2
          candidate=candidate-matmul(a(:,:j-1),matmul(transpose(a(:,:j-1)),candidate))
        end do
        norm=sum(candidate*candidate)
        if(norm>best_norm) then
          best=candidate;best_norm=norm
        end if
        deallocate(candidate)
      end do
      call require(best_norm>epsilon(1._dp),'PCA null basis completion failed');a(:,j)=best/sqrt(best_norm)
    end do
  end subroutine
  real(dp) function pca_rank_likelihood(spectrum,rank,n) result(value)
    ! sklearn 1.6.1 _pca.py _assess_dimension (Minka NIPS 2000).
    real(dp), intent(in) :: spectrum(:)
    integer, intent(in) :: rank,n
    real(dp), parameter :: small=1.e-15_dp
    real(dp) :: pu,pl,pv,pp,pa,variance,m,product,adjusted(size(spectrum)),dimension
    integer :: p,i,j
    p=size(spectrum);value=ieee_value(0._dp,ieee_negative_inf)
    if(spectrum(rank)<small) return
    pu=-rank*log(2._dp)
    do i=1,rank
      dimension=real(p-i+1,dp)/2
      pu=pu+log_gamma(dimension)-log(acos(-1._dp))*dimension
    end do
    pl=-sum(log(spectrum(:rank)))*n/2
    variance=max(small,sum(spectrum(rank+1:))/real(p-rank,dp))
    pv=-log(variance)*n*(p-rank)/2
    m=real(p,dp)*rank-rank*real(rank+1,dp)/2
    pp=log(2*acos(-1._dp))*(m+rank)/2
    pa=0;adjusted=spectrum;adjusted(rank+1:)=variance
    do i=1,rank
      do j=i+1,p
        product=(spectrum(i)-spectrum(j))*(1/adjusted(j)-1/adjusted(i))
        call require(product>0,'PCA MLE spectrum is numerically invalid')
        pa=pa+log(product)+log(real(n,dp))
      end do
    end do
    value=pu+pl+pv+pp-pa/2-rank*log(real(n,dp))/2
  end function
  function pca_covariance(self) result(cov)
    class(pca), intent(in) :: self
    real(dp), allocatable :: cov(:,:),components(:,:),difference(:)
    integer :: j
    call require(allocated(self%components_),'PCA is not fitted')
    components=self%components_
    if(self%whiten) components=components*spread(sqrt(self%explained_variance_),2,size(components,2))
    difference=max(self%explained_variance_-self%noise_variance_,0._dp)
    cov=matmul(transpose(components),components*spread(difference,2,size(components,2)))
    do j=1,size(cov,1)
      cov(j,j)=cov(j,j)+self%noise_variance_
    end do
  end function
  function pca_probability_factor(self) result(l)
    class(pca), intent(in) :: self
    real(dp), allocatable :: l(:,:),cov(:,:)
    call require(allocated(self%components_),'PCA is not fitted')
    call require(self%noise_variance_>0.or. &
      (size(self%components_,1)==size(self%components_,2).and.all(self%explained_variance_>0)), &
      'PCA covariance must be positive definite for precision and scoring')
    cov=self%get_covariance();l=cholesky_factor(cov)
  end function
  function pca_precision(self) result(precision)
    class(pca), intent(in) :: self
    real(dp), allocatable :: precision(:,:),l(:,:),rhs(:)
    integer :: p,j
    call require(allocated(self%components_),'PCA is not fitted')
    if(self%noise_variance_<0)then
      precision=pca_indefinite_precision(self);return
    end if
    l=pca_probability_factor(self);p=size(l,1);allocate(precision(p,p),rhs(p))
    do j=1,p
      rhs=0;rhs(j)=1;precision(:,j)=solve_upper(transpose(l),solve_lower(l,rhs))
    end do
  end function
  function pca_inverse_square(a)result(inverse)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::inverse(:,:),lu(:,:),rhs(:)
    integer,allocatable::pivots(:)
    integer::n,j,i,k,info,sign_det
    real(dp)::logabsdet,temp
    call require(all(ieee_is_finite(a)),'PCA precision inverse requires finite values')
    call factor_logdet(a,lu,pivots,info,sign_det,logabsdet)
    call require(info==0,'PCA covariance must be positive definite or nonsingular for precision and scoring')
    n=size(a,1);allocate(inverse(n,n),rhs(n))
    do j=1,n
      rhs=0;rhs(j)=1
      do k=1,n
        i=pivots(k);temp=rhs(k);rhs(k)=rhs(i);rhs(i)=temp
      end do
      do i=1,n
        rhs(i)=rhs(i)-dot_product(lu(i,:i-1),rhs(:i-1))
      end do
      do i=n,1,-1
        rhs(i)=(rhs(i)-dot_product(lu(i,i+1:),rhs(i+1:)))/lu(i,i)
      end do
      inverse(:,j)=rhs
    end do
  end function
  function pca_indefinite_precision(self)result(precision)
    ! Source's inversion lemma also operates on negative sparse noise estimates.
    class(pca),intent(in)::self
    real(dp),allocatable::precision(:,:),components(:,:),difference(:),middle(:,:)
    integer::p,k,j
    p=size(self%components_,2);k=size(self%components_,1)
    if(k==0)then
      allocate(precision(p,p));precision=0
      do j=1,p
        precision(j,j)=1/self%noise_variance_
      end do
      return
    end if
    components=self%components_
    if(self%whiten)components=components*spread(sqrt(self%explained_variance_),2,p)
    difference=max(self%explained_variance_-self%noise_variance_,0._dp)
    call require(all(difference>0),'PCA precision inverse requires finite values')
    middle=matmul(components,transpose(components))/self%noise_variance_
    do j=1,k
      middle(j,j)=middle(j,j)+1/difference(j)
    end do
    precision=matmul(transpose(components),matmul(pca_inverse_square(middle),components))
    precision=precision/(-self%noise_variance_**2)
    do j=1,p
      precision(j,j)=precision(j,j)+1/self%noise_variance_
    end do
  end function
  function pca_score_samples(self,x) result(scores)
    class(pca), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: scores(:),l(:,:),centered(:,:),precision(:,:)
    real(dp) :: normalizer
    integer :: i,j
    call require(allocated(self%components_),'PCA is not fitted')
    if(self%noise_variance_<0)then
      call check_xy(transpose(x),size(self%mean_));precision=self%get_precision()
      centered=x-spread(self%mean_,1,size(x,1))
      scores=-.5_dp*sum(centered*matmul(centered,precision),dim=2)
      scores=scores-.5_dp*(size(x,2)*log(2*acos(-1._dp))-fast_logdet(precision))
      return
    end if
    call check_xy(transpose(x),size(self%mean_));l=pca_probability_factor(self)
    normalizer=size(x,2)*log(2*acos(-1._dp))
    do j=1,size(l,1)
      normalizer=normalizer+2*log(l(j,j))
    end do
    centered=x-spread(self%mean_,1,size(x,1));allocate(scores(size(x,1)))
    do i=1,size(x,1)
      scores(i)=-.5_dp*(sum(solve_lower(l,centered(i,:))**2)+normalizer)
    end do
  end function
  real(dp) function pca_score(self,x) result(score)
    class(pca), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    score=sum(self%score_samples(x))/size(x,1)
  end function
  function pca_transform(self,x) result(z)
    class(pca), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:),scale(:),location(:,:)
    type(ieee_status_type)::status
    integer::j
    call require(allocated(self%components_),'PCA is not fitted')
    call check_xy(transpose(x),size(self%mean_))
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    ! Source _BasePCA._transform centers after projection, unlike fit_transform.
    if(self%fit_svd_solver_=='arpack')then
      z=matmul(x,transpose(self%components_))- &
        spread(matmul(self%mean_,transpose(self%components_)),1,size(x,1))
    else
      location=pca_project(reshape(self%mean_,[1,size(self%mean_)]),self%components_)
      z=pca_project(x,self%components_)-spread(location(1,:),1,size(x,1))
    end if
    if(self%whiten)then
      scale=sqrt(self%explained_variance_)
      do j=1,size(scale)
        if(ieee_is_finite(scale(j)))scale(j)=max(scale(j),epsilon(1._dp))
      end do
      z=z/spread(scale,1,size(x,1))
    end if
    call ieee_set_status(status)
  end function
  function pca_inverse(self,z) result(x)
    class(pca), intent(in) :: self
    real(dp), intent(in) :: z(:,:)
    real(dp), allocatable :: x(:,:),components(:,:)
    type(ieee_status_type)::status
    call require(allocated(self%components_),'PCA is not fitted')
    call require(size(z,2)==size(self%components_,1),'PCA inverse component count differs')
    ! Source inverse_transform accepts nonfinite coordinates and empty batches.
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    components=self%components_
    if(self%whiten)components=components*spread(sqrt(self%explained_variance_),2,size(components,2))
    if(self%fit_svd_solver_=='arpack')then
      x=matmul(z,components)+spread(self%mean_,1,size(z,1))
    else
      x=pca_product(z,components)+spread(self%mean_,1,size(z,1))
    end if
    call ieee_set_status(status)
  end function
  function pca_fit_transform(self,x,random_state) result(z)
    class(pca), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: z(:,:)
    call pca_fit_core(self,x,z,random_state)
  end function
  function pca_inverse_sparse(self,z)result(x)
    class(pca),intent(in)::self
    type(csr_matrix),intent(in)::z
    real(dp),allocatable::x(:,:),components(:,:)
    call require(allocated(self%components_),'PCA is not fitted')
    call z%validate()
    call require(z%n_rows>0.and.z%n_cols==size(self%components_,1),'PCA sparse inverse shape mismatch')
    call require(all(ieee_is_finite(z%data)),'PCA sparse inverse contains NaN or infinity')
    components=self%components_
    if(self%whiten)components=components*spread(sqrt(self%explained_variance_),2,size(components,2))
    x=z%matmul(components)+spread(self%mean_,1,z%n_rows)
  end function
  subroutine svd_controls(self,n,p,sparse)
    class(truncated_svd), intent(in) :: self
    integer, intent(in) :: n,p
    logical, intent(in) :: sparse
    call require(any(self%algorithm==[character(16)::'full','randomized','arpack']),'unsupported SVD algorithm')
    call require(self%n_iter>=0,'SVD n_iter must be nonnegative')
    call require(self%n_oversamples>0,'SVD n_oversamples must be positive')
    call require(self%random_state>=0,'SVD random_state must be nonnegative')
    call require(any(self%power_iteration_normalizer==[character(8)::'auto','none','LU','QR']), &
      'unsupported SVD power_iteration_normalizer')
    call require(ieee_is_finite(self%tol),'SVD tol must be finite')
    call require(self%tol>=0,'SVD tol must be nonnegative')
    if(sparse) call require(self%algorithm=='randomized'.or.self%algorithm=='arpack', &
      'SVD CSR fitting requires randomized or arpack algorithm')
    if(self%algorithm=='arpack')then
      call require(p>=2,'ARPACK SVD requires at least two features')
      call require(self%n_components>0.and.self%n_components<min(n,p),'ARPACK SVD requires 0 < n_components < min(shape)')
      return
    end if
    if(self%algorithm=='full') then
      call require(self%n_components>0.and.self%n_components<=min(n,p),'invalid SVD n_components')
    else
      call require(p>=2,'randomized SVD requires at least two features')
      call require(self%n_components>0.and.self%n_components<=p,'invalid SVD n_components')
      call require(self%n_components<=huge(1)-self%n_oversamples,'SVD sampling dimension exceeds integer capacity')
    end if
  end subroutine
  subroutine svd_arpack_core(self,x,sparse_x,fit_transformed)
    class(truncated_svd),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::sparse_x
    real(dp),allocatable,optional,intent(out)::fit_transformed(:,:)
    real(dp),allocatable::u(:,:),s(:),vt(:,:),z(:,:),means(:),variance(:)
    real(dp)::total
    integer::n,p,k,j,info
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    character(96)::message
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.);call ieee_set_flag(ieee_all,.false.)
    if(present(sparse_x))then
      call sparse_x%validate();n=sparse_x%n_rows;p=sparse_x%n_cols
      call require(n>0.and.p>0,'SVD CSR shape must be nonempty')
      call require(all(ieee_is_finite(sparse_x%data)),'SVD CSR data must be finite')
      call svd_controls(self,n,p,.true.)
    else
      call check_x(x);n=size(x,1);p=size(x,2);call svd_controls(self,n,p,.false.)
    end if
    k=self%n_components
    call arpack_svd_factors(n,p,k,self%random_state,self%tol,forward,backward,u,s,vt,info)
    write(message,'(A,I0)')'TruncatedSVD ARPACK iteration/extraction failed with info=',info
    call require(info==0,trim(message))
    self%components_=vt;self%singular_values_=s;self%n_components_=k;self%n_features_in_=p
    if(self%tol>0)then
      if(present(sparse_x))then
        z=self%transform(sparse_x)
      else
        z=self%transform(x)
      end if
    else
      z=u*spread(s,1,n)
    end if
    if(present(sparse_x))then
      ! Source uses raw sparse moment semantics, including duplicate storage.
      call mean_variance_axis(sparse_x,0,means,variance);total=sum(variance)
    else
      total=0
      do j=1,p
        total=total+sum((x(:,j)-sum(x(:,j))/n)**2)/n
      end do
    end if
    call svd_statistics(self,z,total)
    self%explained_variance_ratio_=self%explained_variance_/total
    if(present(fit_transformed))call move_alloc(z,fit_transformed)
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  contains
    subroutine forward(input,output)
      real(dp),intent(in)::input(:)
      real(dp),intent(out)::output(:)
      integer::row,entry
      if(present(sparse_x))then
        output=0
        do row=1,n
          do entry=sparse_x%indptr(row),sparse_x%indptr(row+1)-1
            output(row)=output(row)+sparse_x%data(entry)*input(sparse_x%indices(entry))
          end do
        end do
      else
        output=matmul(x,input)
      end if
    end subroutine
    subroutine backward(input,output)
      real(dp),intent(in)::input(:)
      real(dp),intent(out)::output(:)
      integer::row,entry,col
      if(present(sparse_x))then
        output=0
        do row=1,n
          do entry=sparse_x%indptr(row),sparse_x%indptr(row+1)-1
            col=sparse_x%indices(entry);output(col)=output(col)+sparse_x%data(entry)*input(row)
          end do
        end do
      else
        output=matmul(transpose(x),input)
      end if
    end subroutine
  end subroutine
  subroutine svd_orient(self,u,vt)
    class(truncated_svd), intent(inout) :: self
    real(dp), intent(inout) :: u(:,:),vt(:,:)
    real(dp), allocatable :: v(:,:)
    integer :: j,index
    ! Complete only this estimator's zero-singular bases, as in PCA.
    call pca_complete_columns(u);v=transpose(vt);call pca_complete_columns(v);vt=transpose(v)
    do j=1,size(vt,1)
      index=maxloc(abs(vt(j,:)),dim=1)
      if(vt(j,index)>=0) cycle
      vt(j,:)=-vt(j,:);u(:,j)=-u(:,j)
    end do
    self%components_=vt;self%n_components_=size(vt,1);self%n_features_in_=size(vt,2)
  end subroutine
  subroutine svd_statistics(self,z,total)
    class(truncated_svd), intent(inout) :: self
    real(dp), intent(in) :: z(:,:),total
    integer :: j
    self%explained_variance_=self%singular_values_*0
    do j=1,size(z,2)
      self%explained_variance_(j)=sum((z(:,j)-sum(z(:,j))/size(z,1))**2)/size(z,1)
    end do
    self%explained_variance_ratio_=self%explained_variance_*0
    if(self%algorithm=='full')then
      ! Keep the separately documented native exact-SVD extension convention.
      if(total>0)self%explained_variance_ratio_=self%explained_variance_/total
    else
      do j=1,size(self%explained_variance_)
        self%explained_variance_ratio_(j)=ieee_quotient(self%explained_variance_(j),total)
      end do
    end if
  end subroutine
  subroutine svd_fit(self,x)
    class(truncated_svd), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: u(:,:),values(:),vectors(:,:),vt(:,:),z(:,:)
    real(dp) :: total
    type(legacy_random_state) :: rng
    integer :: k,j,n,p
    if(self%algorithm=='arpack')then
      call svd_arpack_core(self,x=x);return
    end if
    call check_x(x);n=size(x,1);p=size(x,2);k=self%n_components;call svd_controls(self,n,p,.false.)
    if(self%algorithm=='full') then
      allocate(u(n,p),values(p),vectors(p,p));call dense_svd(x,values,u,vectors)
      self%components_=transpose(vectors(:,:k));self%singular_values_=values(:k)
      self%n_components_=k;self%n_features_in_=p
    else
      call rng%seed(self%random_state)
      call randomized_svd(x,k,rng,values,u,vt,n_iter=self%n_iter,n_oversamples=self%n_oversamples, &
        power_iteration_normalizer=self%power_iteration_normalizer,flip_sign=.false.)
      call svd_orient(self,u,vt);self%singular_values_=values
    end if
    z=matmul(x,transpose(self%components_));total=0
    do j=1,p
      total=total+sum((x(:,j)-sum(x(:,j))/n)**2)/n
    end do
    call svd_statistics(self,z,total)
  end subroutine
  subroutine svd_fit_sparse(self,x)
    class(truncated_svd), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable :: u(:,:),s(:),vt(:,:),z(:,:)
    type(legacy_random_state) :: rng
    if(self%algorithm=='arpack')then
      call svd_arpack_core(self,sparse_x=x);return
    end if
    call x%validate();call require(x%n_rows>0.and.x%n_cols>0,'SVD CSR shape must be nonempty')
    call require(all(ieee_is_finite(x%data)),'SVD CSR data must be finite')
    call svd_controls(self,x%n_rows,x%n_cols,.true.);call rng%seed(self%random_state)
    call randomized_svd(x,self%n_components,rng,s,u,vt,n_iter=self%n_iter,n_oversamples=self%n_oversamples, &
      power_iteration_normalizer=self%power_iteration_normalizer,flip_sign=.false.)
    call svd_orient(self,u,vt);self%singular_values_=s;z=x%matmul(transpose(self%components_))
    call svd_statistics(self,z,svd_sparse_variance(x))
  end subroutine
  real(dp) function svd_sparse_variance(x) result(total)
    type(csr_matrix), intent(in) :: x
    real(dp),allocatable::means(:),variance(:)
    ! sklearn uses raw stored-entry moments, without coalescing duplicates.
    call mean_variance_axis(x,0,means,variance);total=sum(variance)
  end function
  function svd_transform_sparse(self,x) result(z)
    class(truncated_svd), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable :: z(:,:)
    call require(allocated(self%components_),'truncated_svd is not fitted');call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'SVD CSR shape must be nonempty')
    call require(all(ieee_is_finite(x%data)),'SVD CSR data must be finite')
    call require(x%n_cols==size(self%components_,2),'SVD CSR feature count mismatch')
    z=x%matmul(transpose(self%components_))
  end function
  function svd_fit_transform_sparse(self,x) result(z)
    class(truncated_svd), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable :: z(:,:)
    if(self%algorithm=='arpack')then
      call svd_arpack_core(self,sparse_x=x,fit_transformed=z);return
    end if
    call self%fit(x);z=self%transform(x)
  end function
  function svd_transform(self,x) result(z)
    class(truncated_svd), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call require(allocated(self%components_),'truncated_svd is not fitted')
    call check_xy(transpose(x),size(self%components_,2)); z=matmul(x,transpose(self%components_))
  end function
  function svd_inverse(self,z) result(x)
    class(truncated_svd), intent(in) :: self
    real(dp), intent(in) :: z(:,:)
    real(dp), allocatable :: x(:,:)
    call require(allocated(self%components_),'truncated_svd is not fitted')
    call check_xy(transpose(z),size(self%components_,1)); x=matmul(z,self%components_)
  end function
  function svd_fit_transform(self,x) result(z)
    class(truncated_svd), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    if(self%algorithm=='arpack')then
      call svd_arpack_core(self,x=x,fit_transformed=z);return
    end if
    call self%fit(x); z=self%transform(x)
  end function
  function nmf_fit_transform(self,x,w0,h0) result(w)
    class(nmf), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: w0(:,:),h0(:,:)
    real(dp), allocatable :: w(:,:)
    call nmf_controls(self)
    w=nmf_factor_fit(self,x,w0,h0)
  end function
  subroutine nmf_fit(self,x,w0,h0)
    class(nmf), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: w0(:,:),h0(:,:)
    real(dp), allocatable :: w(:,:)
    w=self%fit_transform(x,w0,h0)
  end subroutine
  function nmf_transform(self,x) result(w)
    class(nmf), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: w(:,:)
    call require(allocated(self%components_),'NMF is not fitted')
    call nmf_controls(self)
    w=nmf_factor_transform(self,x)
  end function
  function nmf_fit_transform_sparse(self,x,w0,h0)result(w)
    class(nmf),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::w0(:,:),h0(:,:)
    real(dp),allocatable::w(:,:)
    type(csr_matrix)::prepared
    call nmf_controls(self)
    prepared=nmf_prepare_sparse(x,self%beta_loss,self%solver)
    w=nmf_factor_fit_sparse(self,prepared,w0,h0)
  end function
  subroutine nmf_fit_sparse(self,x,w0,h0)
    class(nmf),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::w0(:,:),h0(:,:)
    real(dp),allocatable::w(:,:)
    w=self%fit_transform(x,w0,h0)
  end subroutine
  function nmf_transform_sparse(self,x)result(w)
    class(nmf),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::w(:,:)
    type(csr_matrix)::prepared
    call require(allocated(self%components_),'NMF is not fitted')
    call nmf_controls(self)
    prepared=nmf_prepare_sparse(x,self%beta_loss,self%solver)
    w=nmf_factor_transform_sparse(self,prepared)
  end function
  function nmf_inverse_r1(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:)
    real(dp),allocatable::x(:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r2(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:)
    real(dp),allocatable::x(:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r3(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:)
    real(dp),allocatable::x(:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r4(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:)
    real(dp),allocatable::x(:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r5(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:,:)
    real(dp),allocatable::x(:,:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r6(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:,:,:)
    real(dp),allocatable::x(:,:,:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r7(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:,:,:,:)
    real(dp),allocatable::x(:,:,:,:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r8(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:,:,:,:,:)
    real(dp),allocatable::x(:,:,:,:,:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r9(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:,:,:,:,:,:)
    real(dp),allocatable::x(:,:,:,:,:,:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r10(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:,:,:,:,:,:,:)
    real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r11(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:,:,:,:,:,:,:,:)
    real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r12(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:,:,:,:,:,:,:,:,:)
    real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r13(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:,:,:,:,:,:,:,:,:,:)
    real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r14(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_r15(self,w)result(x)
    class(nmf),intent(in)::self
    real(dp),intent(in)::w(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    real(dp),allocatable::x(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_csr(self,w)result(x)
    class(nmf),intent(in)::self
    type(csr_matrix),intent(in)::w
    real(dp),allocatable::x(:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function
  function nmf_inverse_csc(self,w)result(x)
    class(nmf),intent(in)::self
    type(csc_matrix),intent(in)::w
    real(dp),allocatable::x(:,:)
    call require(allocated(self%components_),'nmf is not fitted')
    x=nmf_reconstruct(w,self%components_)
  end function

  subroutine nmf_controls(self)
    class(nmf), intent(in) :: self
    call require(self%solver=='mu'.or.self%solver=='cd','unknown NMF solver')
    call require(self%n_components>=0.and.self%max_iter>0.and.self%random_state>=0,'invalid NMF controls')
    call require(all(ieee_is_finite([self%tol,self%alpha_w,self%alpha_h,self%l1_ratio,self%beta_loss])), &
      'NMF controls must be finite')
    call require(self%tol>=0.and.self%alpha_w>=0.and.(self%alpha_h==-1.or.self%alpha_h>=0), &
      'NMF tolerance/regularization must be nonnegative (alpha_h -1 means same)')
    call require(self%l1_ratio>=0.and.self%l1_ratio<=1,'NMF l1_ratio must lie in [0,1]')
    call require(any(self%init==[character(8)::'auto','random','custom','nndsvd','nndsvda','nndsvdar']), &
      'unknown NMF initializer')
    if(self%solver=='cd') call require(self%beta_loss==2,'NMF cd solver requires Frobenius beta_loss=2')
  end subroutine
  subroutine nmf_cd_data(x)
    real(dp), intent(in) :: x(:,:)
    call check_x(x);call require(all(x>=0),'NMF requires nonnegative X')
    call require(maxval(x)<=huge(1._dp)**(1._dp/3)/ &
      (64*real(max(size(x,1),size(x,2)),dp)),'NMF data exceeds working range')
  end subroutine
  subroutine nmf_cd_regularization(self,n,p,l1w,l2w,l1h,l2h)
    class(nmf), intent(in) :: self
    integer, intent(in) :: n,p
    real(dp), intent(out) :: l1w,l2w,l1h,l2h
    real(dp) :: ah
    ah=self%alpha_h;if(ah==-1) ah=self%alpha_w
    call require(max(self%alpha_w,ah)<=huge(1._dp)**(1._dp/3)/(64*real(max(n,p),dp)), &
      'NMF regularization exceeds working range')
    l1w=p*self%alpha_w*self%l1_ratio;l2w=p*self%alpha_w*(1-self%l1_ratio)
    l1h=n*ah*self%l1_ratio;l2h=n*ah*(1-self%l1_ratio)
  end subroutine
  real(dp) function nmf_cd_sweep(x,w,other,l1,l2,shuffle,rng,sparse,transposed) result(violation)
    real(dp), optional,intent(in) :: x(:,:)
    type(csr_matrix),optional,intent(in)::sparse
    logical,optional,intent(in)::transposed
    real(dp), intent(in) :: other(:,:),l1,l2
    real(dp), intent(inout) :: w(:,:)
    logical, intent(in) :: shuffle
    type(legacy_random_state), intent(inout) :: rng
    real(dp), allocatable :: gram(:,:),cross(:,:)
    real(dp) :: gradient,projected,hessian,limit,candidate
    integer :: order(size(other,2)),i,r,s,t,k,j,temp
    k=size(other,2)
    if(present(sparse))then
      limit=huge(1._dp)**(1._dp/3)/(64*real(max(sparse%n_rows,sparse%n_cols,k),dp))
    else
      limit=huge(1._dp)**(1._dp/3)/(64*real(max(size(x,1),size(x,2),k),dp))
    end if
    call require(all(ieee_is_finite(w)).and.all(ieee_is_finite(other)),'NMF factors must be finite')
    call require(maxval(w)<=limit.and.maxval(other)<=limit,'NMF factors exceed working range')
    gram=matmul(transpose(other),other)
    if(present(sparse))then
      cross=nmf_sparse_cross(sparse,other,transposed)
    else
      cross=matmul(x,other)
    end if
    do t=1,k
      gram(t,t)=gram(t,t)+l2
    end do
    cross=cross-l1;order=[(t,t=1,k)]
    if(shuffle) then
      do i=k,2,-1
        j=rng%integer_index(i);temp=order(i);order(i)=order(j);order(j)=temp
      end do
    end if
    violation=0
    do s=1,k
      t=order(s);hessian=gram(t,t)
      do i=1,size(w,1)
        gradient=-cross(i,t)
        do r=1,k
          gradient=gradient+gram(t,r)*w(i,r)
        end do
        projected=gradient
        if(w(i,t)==0) projected=min(0._dp,gradient)
        violation=violation+abs(projected)
        if(hessian==0) cycle
        if(hessian<1) call require(abs(gradient)<=huge(1._dp)*hessian/4,'NMF coordinate step exceeds working range')
        candidate=max(w(i,t)-gradient/hessian,0._dp)
        call require(candidate<=limit,'NMF factors exceed working range')
        w(i,t)=candidate
      end do
    end do
  end function
  subroutine nmf_cd_solve(self,x,w,h,update_h,n_iter,violation,initial,converged)
    class(nmf), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(inout) :: w(:,:),h(:,:)
    logical, intent(in) :: update_h
    integer, intent(out) :: n_iter
    real(dp), intent(out) :: violation,initial
    logical, intent(out) :: converged
    real(dp), allocatable :: ht(:,:)
    real(dp) :: l1w,l2w,l1h,l2h
    type(legacy_random_state) :: rng
    integer :: it
    call nmf_cd_regularization(self,size(x,1),size(x,2),l1w,l2w,l1h,l2h)
    call rng%seed(self%random_state);ht=transpose(h);initial=0;converged=.false.
    do it=1,self%max_iter
      violation=nmf_cd_sweep(x,w,ht,l1w,l2w,self%shuffle,rng)
      if(update_h) violation=violation+nmf_cd_sweep(transpose(x),ht,w,l1h,l2h,self%shuffle,rng)
      if(it==1) initial=violation
      if(initial==0) then
        converged=.true.;exit
      end if
      if(violation/initial<=self%tol) then
        converged=.true.;exit
      end if
    end do
    n_iter=min(it,self%max_iter);if(update_h) h=transpose(ht)
  end subroutine
  subroutine nmf_cd_solve_sparse(self,x,w,h,update_h,n_iter,violation,initial,converged)
    class(nmf), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), intent(inout) :: w(:,:),h(:,:)
    logical, intent(in) :: update_h
    integer, intent(out) :: n_iter
    real(dp), intent(out) :: violation,initial
    logical, intent(out) :: converged
    real(dp), allocatable :: ht(:,:)
    real(dp) :: l1w,l2w,l1h,l2h
    type(legacy_random_state) :: rng
    integer :: it
    call nmf_cd_regularization(self,x%n_rows,x%n_cols,l1w,l2w,l1h,l2h)
    call rng%seed(self%random_state);ht=transpose(h);initial=0;converged=.false.
    do it=1,self%max_iter
      violation=nmf_cd_sweep(w=w,other=ht,l1=l1w,l2=l2w,shuffle=self%shuffle,rng=rng,sparse=x,transposed=.false.)
      if(update_h) violation=violation+nmf_cd_sweep(w=ht,other=w,l1=l1h,l2=l2h, &
        shuffle=self%shuffle,rng=rng,sparse=x,transposed=.true.)
      if(it==1) initial=violation
      if(initial==0) then
        converged=.true.;exit
      end if
      if(violation/initial<=self%tol) then
        converged=.true.;exit
      end if
    end do
    n_iter=min(it,self%max_iter);if(update_h) h=transpose(ht)
  end subroutine
  function nmf_factor_fit(self,x,w0,h0) result(w)
    class(nmf), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: w0(:,:),h0(:,:)
    real(dp), allocatable :: w(:,:),h(:,:)
    real(dp) :: l1w,l2w,l1h,l2h
    integer :: k,n,p
    call nmf_cd_data(x);n=size(x,1);p=size(x,2);k=self%n_components
    if(self%beta_loss<=0) call require(all(x>0),'NMF nonpositive beta requires strictly positive X')
    if(k==0) then
      k=p
      if(self%init=='custom'.and.present(h0)) k=size(h0,1)
    end if
    call require(k>0,'NMF component count must be positive')
    if(any(self%init==[character(8)::'nndsvd','nndsvda','nndsvdar'])) &
      call require(k<=min(n,p),'NMF NNDSVD requires components <= min(samples,features)')
    if(self%init=='custom') then
      call require(present(w0).and.present(h0),'NMF custom initialization requires W and H')
      call require(all(shape(w0)==[n,k]).and.all(shape(h0)==[k,p]),'NMF initializer shape mismatch')
      call require(all(ieee_is_finite(w0)).and.all(ieee_is_finite(h0)),'NMF initializer must be finite')
      call require(all(w0>=0).and.all(h0>=0),'NMF initializer must be nonnegative')
      call require(maxval(w0)>0.and.maxval(h0)>0,'NMF initializer must not be all zero')
    end if
    call nmf_initialize_factors(x,k,self%init,self%random_state,w,h,w0,h0)
    self%n_components_=k;self%n_features_in_=p
    self%cd_violation_=0;self%cd_initial_violation_=0
    self%mu_initial_error_=0;self%mu_error_=0;self%mu_previous_error_=0
    if(self%solver=='cd') then
      call nmf_cd_solve(self,x,w,h,.true.,self%n_iter_,self%cd_violation_,self%cd_initial_violation_,self%converged_)
      self%reconstruction_err_=sqrt(sum((x-matmul(w,h))**2))
    else
      call nmf_cd_regularization(self,n,p,l1w,l2w,l1h,l2h)
      call nmf_mu_solve(x,w,h,self%beta_loss,self%max_iter,self%tol,l1w,l2w,l1h,l2h,.true., &
        self%n_iter_,self%converged_,self%mu_initial_error_,self%mu_error_,self%mu_previous_error_)
      self%reconstruction_err_=self%mu_error_
    end if
    self%components_=h
  end function
  function nmf_factor_fit_sparse(self,x,w0,h0) result(w)
    class(nmf), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), optional, intent(in) :: w0(:,:),h0(:,:)
    real(dp), allocatable :: w(:,:),h(:,:)
    real(dp) :: l1w,l2w,l1h,l2h
    integer :: k,n,p
    n=x%n_rows;p=x%n_cols;k=self%n_components
    if(k==0) then
      k=p
      if(self%init=='custom'.and.present(h0)) k=size(h0,1)
    end if
    call require(k>0,'NMF component count must be positive')
    if(any(self%init==[character(8)::'nndsvd','nndsvda','nndsvdar'])) &
      call require(k<=min(n,p),'NMF NNDSVD requires components <= min(samples,features)')
    if(self%init=='custom') then
      call require(present(w0).and.present(h0),'NMF custom initialization requires W and H')
      call require(all(shape(w0)==[n,k]).and.all(shape(h0)==[k,p]),'NMF initializer shape mismatch')
      call require(all(ieee_is_finite(w0)).and.all(ieee_is_finite(h0)),'NMF initializer must be finite')
      call require(all(w0>=0).and.all(h0>=0),'NMF initializer must be nonnegative')
      call require(maxval(w0)>0.and.maxval(h0)>0,'NMF initializer must not be all zero')
    end if
    call nmf_initialize_factors(x,k,self%init,self%random_state,w,h,w0,h0)
    self%n_components_=k;self%n_features_in_=p
    self%cd_violation_=0;self%cd_initial_violation_=0
    self%mu_initial_error_=0;self%mu_error_=0;self%mu_previous_error_=0
    if(self%solver=='cd') then
      call nmf_cd_solve_sparse(self,x,w,h,.true.,self%n_iter_,self%cd_violation_,self%cd_initial_violation_,self%converged_)
      self%reconstruction_err_=nmf_sparse_error(x,w,h,2._dp)
    else
      call nmf_cd_regularization(self,n,p,l1w,l2w,l1h,l2h)
      call nmf_mu_solve(x,w,h,self%beta_loss,self%max_iter,self%tol,l1w,l2w,l1h,l2h,.true., &
        self%n_iter_,self%converged_,self%mu_initial_error_,self%mu_error_,self%mu_previous_error_)
      self%reconstruction_err_=self%mu_error_
    end if
    self%components_=h
  end function
  function nmf_factor_transform(self,x,n_iterations) result(w)
    class(nmf), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, optional, intent(out) :: n_iterations
    real(dp), allocatable :: w(:,:),h(:,:)
    real(dp) :: violation,initial,l1w,l2w,l1h,l2h,last,previous
    logical :: converged
    integer :: n_iter
    call nmf_cd_data(x)
    if(self%beta_loss<=0) call require(all(x>0),'NMF nonpositive beta requires strictly positive X')
    call require(size(x,2)==self%n_features_in_,'NMF query feature count mismatch')
    call require(all(ieee_is_finite(self%components_)),'NMF transform components must be finite')
    call require(all(self%components_>=0),'NMF transform components must be nonnegative')
    call require(maxval(self%components_)>0,'NMF transform components must not be all zero')
    allocate(w(size(x,1),self%n_components_));w=0;h=self%components_
    if(self%solver=='cd') then
      call nmf_cd_solve(self,x,w,h,.false.,n_iter,violation,initial,converged)
    else
      w=sqrt(sum(x)/real(size(x),dp)/self%n_components_)
      call nmf_cd_regularization(self,size(x,1),size(x,2),l1w,l2w,l1h,l2h)
      call nmf_mu_solve(x,w,h,self%beta_loss,self%max_iter,self%tol,l1w,l2w,l1h,l2h,.false., &
        n_iter,converged,initial,last,previous)
    end if
    if(present(n_iterations)) n_iterations=n_iter
  end function
  function nmf_factor_transform_sparse(self,x,n_iterations) result(w)
    class(nmf), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    integer, optional, intent(out) :: n_iterations
    real(dp), allocatable :: w(:,:),h(:,:)
    real(dp) :: violation,initial,l1w,l2w,l1h,l2h,last,previous
    logical :: converged
    integer :: n_iter
    call x%validate()
    call require(x%n_cols==self%n_features_in_,'NMF query feature count mismatch')
    call require(all(ieee_is_finite(self%components_)),'NMF transform components must be finite')
    call require(all(self%components_>=0),'NMF transform components must be nonnegative')
    call require(maxval(self%components_)>0,'NMF transform components must not be all zero')
    allocate(w(x%n_rows,self%n_components_));w=0;h=self%components_
    if(self%solver=='cd') then
      call nmf_cd_solve_sparse(self,x,w,h,.false.,n_iter,violation,initial,converged)
    else
      w=sqrt(sum(x%data)/(real(x%n_rows,dp)*x%n_cols)/self%n_components_)
      call nmf_cd_regularization(self,x%n_rows,x%n_cols,l1w,l2w,l1h,l2h)
      call nmf_mu_solve(x,w,h,self%beta_loss,self%max_iter,self%tol,l1w,l2w,l1h,l2h,.false., &
        n_iter,converged,initial,last,previous)
    end if
    if(present(n_iterations)) n_iterations=n_iter
  end function
end module
