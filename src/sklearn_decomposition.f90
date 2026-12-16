module sklearn_decomposition
  use sklearn_pca,only:pca,arpack_svd_factors,pca_complete_columns
  use sklearn_nmf_reconstruction,only:nmf_reconstruct
  use sklearn_csc,only:csc_matrix,csr_from_csc,csc_from_csr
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
    module procedure non_negative_factorization_dense_state,non_negative_factorization_sparse_state
    module procedure non_negative_factorization_csc,non_negative_factorization_csc_state
  end interface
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
    procedure,private::fit_csc=>nmf_fit_csc
    generic :: fit=>fit_dense,fit_sparse,fit_csc
    procedure,private :: fit_transform_dense=>nmf_fit_transform,fit_transform_sparse=>nmf_fit_transform_sparse
    procedure,private::fit_transform_csc=>nmf_fit_transform_csc
    generic :: fit_transform=>fit_transform_dense,fit_transform_sparse,fit_transform_csc
    procedure,private :: transform_dense=>nmf_transform,transform_sparse=>nmf_transform_sparse
    procedure,private::transform_csc=>nmf_transform_csc
    generic :: transform=>transform_dense,transform_sparse,transform_csc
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
  function nmf_csc_values(x)result(values)
    ! sklearn 1.6.1 zips CSC X.data with CSR _special_sparse_dot predictions.
    ! Keep this storage-order behavior local to CSC non-Frobenius MU calls.
    type(csr_matrix),intent(in)::x
    type(csc_matrix)::columns
    real(dp),allocatable::values(:)
    columns=csc_from_csr(x);values=columns%data
  end function
  subroutine nmf_fit_csc(self,x,w0,h0,random_state)
    class(nmf),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),optional,intent(in)::w0(:,:),h0(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix)::rows
    real(dp),allocatable::w(:,:)
    rows=decomposition_csc_rows(x)
    w=nmf_fit_transform_sparse_core(self,rows,w0,h0,random_state,.true.)
  end subroutine
  function nmf_fit_transform_csc(self,x,w0,h0,random_state)result(w)
    class(nmf),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),optional,intent(in)::w0(:,:),h0(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix)::rows
    real(dp),allocatable::w(:,:)
    rows=decomposition_csc_rows(x)
    w=nmf_fit_transform_sparse_core(self,rows,w0,h0,random_state,.true.)
  end function
  function nmf_transform_csc(self,x,random_state)result(w)
    class(nmf),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix)::rows
    real(dp),allocatable::w(:,:)
    call require(allocated(self%components_),'NMF is not fitted')
    rows=decomposition_csc_rows(x)
    ! validate_data(ensure_non_negative=True) checks the entire stored buffer.
    call require(all(x%data>=0),'NMF requires nonnegative X')
    w=nmf_transform_sparse_core(self,rows,random_state,.true.)
  end function
  subroutine svd_fit_csc(self,x,random_state)
    class(truncated_svd),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix)::rows
    rows=decomposition_csc_rows(x);call svd_fit_sparse(self,rows,random_state)
    call svd_csc_ratio(self,x)
  end subroutine
  function svd_fit_transform_csc(self,x,random_state)result(z)
    class(truncated_svd),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix)::rows
    real(dp),allocatable::z(:,:)
    rows=decomposition_csc_rows(x);z=svd_fit_transform_sparse(self,rows,random_state)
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
  function svd_names(self,input_features)result(names)
    class(truncated_svd),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    character(:),allocatable::names(:)
    call require(allocated(self%components_),'TruncatedSVD is not fitted')
    names=component_feature_names('truncatedsvd',self%n_features_in_,size(self%components_,1),input_features)
  end function

  ! sklearn 1.6.1 decomposition._nmf.non_negative_factorization (BSD-3-Clause).
  ! See THIRD_PARTY_NOTICES.md. Inputs are preserved; outputs own their storage.
  subroutine non_negative_factorization_csc(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle)
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::rows
    real(dp),allocatable,intent(out)::w(:,:),h(:,:)
    integer,intent(out)::n_iter
    integer,optional,intent(in)::n_components,max_iter,random_state
    real(dp),optional,intent(in)::w0(:,:),h0(:,:),beta_loss,tol,alpha_w,alpha_h,l1_ratio
    character(*),optional,intent(in)::init,solver
    logical,optional,intent(in)::update_h,shuffle
    rows=decomposition_csc_rows(x)
    call non_negative_factorization_sparse_core(rows,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle,csc_input=.true.)
  end subroutine
  subroutine non_negative_factorization_csc_state(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle)
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::rows
    real(dp),allocatable,intent(out)::w(:,:),h(:,:)
    integer,intent(out)::n_iter
    integer,optional,intent(in)::n_components,max_iter
    type(legacy_random_state),intent(inout)::random_state
    real(dp),optional,intent(in)::w0(:,:),h0(:,:),beta_loss,tol,alpha_w,alpha_h,l1_ratio
    character(*),optional,intent(in)::init,solver
    logical,optional,intent(in)::update_h,shuffle
    rows=decomposition_csc_rows(x)
    call non_negative_factorization_sparse_core(rows,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,shuffle=shuffle,state=random_state,csc_input=.true.)
  end subroutine
  subroutine non_negative_factorization_dense(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle)
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::w(:,:),h(:,:)
    integer,intent(out)::n_iter
    integer,optional,intent(in)::n_components,max_iter,random_state
    real(dp),optional,intent(in)::w0(:,:),h0(:,:),beta_loss,tol,alpha_w,alpha_h,l1_ratio
    character(*),optional,intent(in)::init,solver
    logical,optional,intent(in)::update_h,shuffle
    call non_negative_factorization_dense_core(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle)
  end subroutine
  subroutine non_negative_factorization_dense_state(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle)
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::w(:,:),h(:,:)
    integer,intent(out)::n_iter
    integer,optional,intent(in)::n_components,max_iter
    type(legacy_random_state),intent(inout)::random_state
    real(dp),optional,intent(in)::w0(:,:),h0(:,:),beta_loss,tol,alpha_w,alpha_h,l1_ratio
    character(*),optional,intent(in)::init,solver
    logical,optional,intent(in)::update_h,shuffle
    call non_negative_factorization_dense_core(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,shuffle=shuffle,state=random_state)
  end subroutine
  subroutine non_negative_factorization_dense_core(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle,state)
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable, intent(out) :: w(:,:),h(:,:)
    integer, intent(out) :: n_iter
    integer, optional, intent(in) :: n_components,max_iter,random_state
    real(dp), optional, intent(in) :: w0(:,:),h0(:,:),beta_loss,tol,alpha_w,alpha_h,l1_ratio
    character(*), optional, intent(in) :: init,solver
    logical, optional, intent(in) :: update_h,shuffle
    type(legacy_random_state),optional,intent(inout)::state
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
    call nmf_controls(model,present(state))
    fit_h=.true.;if(present(update_h)) fit_h=update_h
    if(fit_h) then
      w=model%fit_transform(x,w0,h0,state);h=model%components_;n_iter=model%n_iter_
    else
      call require(present(h0),'NMF fixed factorization requires H')
      k=model%n_components;if(k==0) k=size(h0,1)
      call require(k>0,'NMF component count must be positive')
      call require(all(shape(h0)==[k,size(x,2)]),'NMF fixed H shape mismatch')
      model%n_components_=k;model%n_features_in_=size(x,2);model%components_=h0
      ! As in sklearn, W is initialized by the solver even when W0 was supplied.
      w=nmf_factor_transform(model,x,n_iter,state);h=model%components_
    end if
  end subroutine
  subroutine non_negative_factorization_sparse(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle)
    type(csr_matrix),intent(in)::x
    real(dp),allocatable,intent(out)::w(:,:),h(:,:)
    integer,intent(out)::n_iter
    integer,optional,intent(in)::n_components,max_iter,random_state
    real(dp),optional,intent(in)::w0(:,:),h0(:,:),beta_loss,tol,alpha_w,alpha_h,l1_ratio
    character(*),optional,intent(in)::init,solver
    logical,optional,intent(in)::update_h,shuffle
    call non_negative_factorization_sparse_core(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle)
  end subroutine
  subroutine non_negative_factorization_sparse_state(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle)
    type(csr_matrix),intent(in)::x
    real(dp),allocatable,intent(out)::w(:,:),h(:,:)
    integer,intent(out)::n_iter
    integer,optional,intent(in)::n_components,max_iter
    type(legacy_random_state),intent(inout)::random_state
    real(dp),optional,intent(in)::w0(:,:),h0(:,:),beta_loss,tol,alpha_w,alpha_h,l1_ratio
    character(*),optional,intent(in)::init,solver
    logical,optional,intent(in)::update_h,shuffle
    call non_negative_factorization_sparse_core(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,shuffle=shuffle,state=random_state)
  end subroutine
  subroutine non_negative_factorization_sparse_core(x,w,h,n_iter,n_components,w0,h0,init,update_h,solver, &
      beta_loss,tol,max_iter,alpha_w,alpha_h,l1_ratio,random_state,shuffle,state,csc_input)
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable, intent(out) :: w(:,:),h(:,:)
    integer, intent(out) :: n_iter
    integer, optional, intent(in) :: n_components,max_iter,random_state
    real(dp), optional, intent(in) :: w0(:,:),h0(:,:),beta_loss,tol,alpha_w,alpha_h,l1_ratio
    character(*), optional, intent(in) :: init,solver
    logical, optional, intent(in) :: update_h,shuffle
    type(legacy_random_state),optional,intent(inout)::state
    type(nmf) :: model
    type(csr_matrix)::prepared
    logical,optional,intent(in)::csc_input
    logical::source_csc
    real(dp),allocatable::source_data(:)
    logical :: fit_h
    integer :: k
    source_csc=.false.
    if(present(csc_input))source_csc=csc_input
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
    call nmf_controls(model,present(state))
    fit_h=.true.;if(present(update_h)) fit_h=update_h
    if(fit_h) then
      w=nmf_fit_transform_sparse_core(model,x,w0,h0,state,source_csc);h=model%components_;n_iter=model%n_iter_
    else
      call require(present(h0),'NMF fixed factorization requires H')
      k=model%n_components;if(k==0) k=size(h0,1)
      call require(k>0,'NMF component count must be positive')
      call require(all(shape(h0)==[k,x%n_cols]),'NMF fixed H shape mismatch')
      model%n_components_=k;model%n_features_in_=x%n_cols;model%components_=h0
      ! As in sklearn, W is initialized by the solver even when W0 was supplied.
      prepared=nmf_prepare_sparse(x,model%beta_loss,model%solver,nonnegative=model%solver/='cd')
      if(source_csc.and.model%solver=='mu'.and.model%beta_loss/=2)source_data=nmf_csc_values(prepared)
      w=nmf_factor_transform_sparse(model,prepared,n_iter,state,source_data);h=model%components_
    end if
  end subroutine
  subroutine svd_controls(self,n,p,sparse,borrowed)
    class(truncated_svd), intent(in) :: self
    integer, intent(in) :: n,p
    logical, intent(in) :: sparse,borrowed
    call require(any(self%algorithm==[character(16)::'full','randomized','arpack']),'unsupported SVD algorithm')
    call require(self%n_iter>=0,'SVD n_iter must be nonnegative')
    call require(self%n_oversamples>0,'SVD n_oversamples must be positive')
    if(.not.borrowed)call require(self%random_state>=0,'SVD random_state must be nonnegative')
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
  subroutine svd_arpack_core(self,x,sparse_x,fit_transformed,random_state)
    class(truncated_svd),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::sparse_x
    real(dp),allocatable,optional,intent(out)::fit_transformed(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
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
      call svd_controls(self,n,p,.true.,present(random_state))
    else
      call check_x(x);n=size(x,1);p=size(x,2);call svd_controls(self,n,p,.false.,present(random_state))
    end if
    k=self%n_components
    call arpack_svd_factors(n,p,k,self%random_state,self%tol,forward,backward,u,s,vt,info,random_state)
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
  subroutine svd_fit(self,x,random_state)
    class(truncated_svd), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: u(:,:),values(:),vectors(:,:),vt(:,:),z(:,:)
    real(dp) :: total
    type(legacy_random_state) :: rng
    integer :: k,j,n,p
    if(self%algorithm=='arpack')then
      call svd_arpack_core(self,x=x,random_state=random_state);return
    end if
    call check_x(x);n=size(x,1);p=size(x,2);k=self%n_components;call svd_controls(self,n,p,.false.,present(random_state))
    if(self%algorithm=='full') then
      allocate(u(n,p),values(p),vectors(p,p));call dense_svd(x,values,u,vectors)
      self%components_=transpose(vectors(:,:k));self%singular_values_=values(:k)
      self%n_components_=k;self%n_features_in_=p
    else
      if(present(random_state))then
        rng=random_state
      else
        call rng%seed(self%random_state)
      end if
      call randomized_svd(x,k,rng,values,u,vt,n_iter=self%n_iter,n_oversamples=self%n_oversamples, &
        power_iteration_normalizer=self%power_iteration_normalizer,flip_sign=.false.)
      if(present(random_state))random_state=rng
      call svd_orient(self,u,vt);self%singular_values_=values
    end if
    z=matmul(x,transpose(self%components_));total=0
    do j=1,p
      total=total+sum((x(:,j)-sum(x(:,j))/n)**2)/n
    end do
    call svd_statistics(self,z,total)
  end subroutine
  subroutine svd_fit_sparse(self,x,random_state)
    class(truncated_svd), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: u(:,:),s(:),vt(:,:),z(:,:)
    type(legacy_random_state) :: rng
    if(self%algorithm=='arpack')then
      call svd_arpack_core(self,sparse_x=x,random_state=random_state);return
    end if
    call x%validate();call require(x%n_rows>0.and.x%n_cols>0,'SVD CSR shape must be nonempty')
    call require(all(ieee_is_finite(x%data)),'SVD CSR data must be finite')
    call svd_controls(self,x%n_rows,x%n_cols,.true.,present(random_state))
    if(present(random_state))then
      rng=random_state
    else
      call rng%seed(self%random_state)
    end if
    call randomized_svd(x,self%n_components,rng,s,u,vt,n_iter=self%n_iter,n_oversamples=self%n_oversamples, &
      power_iteration_normalizer=self%power_iteration_normalizer,flip_sign=.false.)
    if(present(random_state))random_state=rng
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
  function svd_fit_transform_sparse(self,x,random_state) result(z)
    class(truncated_svd), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: z(:,:)
    if(self%algorithm=='arpack')then
      call svd_arpack_core(self,sparse_x=x,random_state=random_state,fit_transformed=z);return
    end if
    call self%fit(x,random_state=random_state);z=self%transform(x)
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
  function svd_fit_transform(self,x,random_state) result(z)
    class(truncated_svd), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: z(:,:)
    if(self%algorithm=='arpack')then
      call svd_arpack_core(self,x=x,random_state=random_state,fit_transformed=z);return
    end if
    call self%fit(x,random_state=random_state); z=self%transform(x)
  end function
  function nmf_fit_transform(self,x,w0,h0,random_state) result(w)
    class(nmf), intent(inout) :: self
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: w0(:,:),h0(:,:)
    real(dp), allocatable :: w(:,:)
    call nmf_controls(self,present(random_state))
    w=nmf_factor_fit(self,x,w0,h0,random_state)
  end function
  subroutine nmf_fit(self,x,w0,h0,random_state)
    class(nmf), intent(inout) :: self
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: w0(:,:),h0(:,:)
    real(dp), allocatable :: w(:,:)
    w=self%fit_transform(x,w0,h0,random_state)
  end subroutine
  function nmf_transform(self,x,random_state) result(w)
    class(nmf), intent(in) :: self
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: w(:,:)
    call require(allocated(self%components_),'NMF is not fitted')
    call nmf_controls(self,present(random_state))
    call nmf_cd_data(x)
    w=nmf_factor_transform(self,x,random_state=random_state)
  end function
  function nmf_fit_transform_sparse(self,x,w0,h0,random_state)result(w)
    class(nmf),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::w0(:,:),h0(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),allocatable::w(:,:)
    w=nmf_fit_transform_sparse_core(self,x,w0,h0,random_state,.false.)
  end function
  function nmf_fit_transform_sparse_core(self,x,w0,h0,random_state,csc_input)result(w)
    class(nmf),intent(inout)::self
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix),intent(in)::x
    logical,intent(in)::csc_input
    real(dp),optional,intent(in)::w0(:,:),h0(:,:)
    real(dp),allocatable::w(:,:)
    type(csr_matrix)::prepared
    real(dp),allocatable::source_data(:)
    call nmf_controls(self,present(random_state))
    prepared=nmf_prepare_sparse(x,self%beta_loss,self%solver, &
      nonnegative=self%solver/='cd'.or.self%init/='custom')
    if(csc_input.and.self%solver=='mu'.and.self%beta_loss/=2)source_data=nmf_csc_values(prepared)
    w=nmf_factor_fit_sparse(self,prepared,w0,h0,random_state,source_data)
  end function
  subroutine nmf_fit_sparse(self,x,w0,h0,random_state)
    class(nmf),intent(inout)::self
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::w0(:,:),h0(:,:)
    real(dp),allocatable::w(:,:)
    w=self%fit_transform(x,w0,h0,random_state)
  end subroutine
  function nmf_transform_sparse(self,x,random_state)result(w)
    class(nmf),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),allocatable::w(:,:)
    w=nmf_transform_sparse_core(self,x,random_state,.false.)
  end function
  function nmf_transform_sparse_core(self,x,random_state,csc_input)result(w)
    class(nmf),intent(in)::self
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix),intent(in)::x
    logical,intent(in)::csc_input
    real(dp),allocatable::w(:,:)
    type(csr_matrix)::prepared
    real(dp),allocatable::source_data(:)
    call require(allocated(self%components_),'NMF is not fitted')
    call nmf_controls(self,present(random_state))
    call x%validate()
    call require(all(ieee_is_finite(x%data)),'NMF CSR data must be finite')
    call require(all(x%data>=0),'NMF requires nonnegative X')
    prepared=nmf_prepare_sparse(x,self%beta_loss,self%solver)
    if(csc_input.and.self%solver=='mu'.and.self%beta_loss/=2)source_data=nmf_csc_values(prepared)
    w=nmf_factor_transform_sparse(self,prepared,random_state=random_state,source_data=source_data)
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

  subroutine nmf_controls(self,borrowed)
    class(nmf), intent(in) :: self
    logical,optional,intent(in)::borrowed
    logical::seed_valid
    seed_valid=self%random_state>=0
    if(present(borrowed))then
      if(borrowed)seed_valid=.true.
    end if
    call require(self%solver=='mu'.or.self%solver=='cd','unknown NMF solver')
    call require(self%n_components>=0.and.self%max_iter>0.and.seed_valid,'invalid NMF controls')
    call require(all(ieee_is_finite([self%tol,self%alpha_w,self%alpha_h,self%l1_ratio,self%beta_loss])), &
      'NMF controls must be finite')
    call require(self%tol>=0.and.self%alpha_w>=0.and.(self%alpha_h==-1.or.self%alpha_h>=0), &
      'NMF tolerance/regularization must be nonnegative (alpha_h -1 means same)')
    call require(self%l1_ratio>=0.and.self%l1_ratio<=1,'NMF l1_ratio must lie in [0,1]')
    call require(any(self%init==[character(8)::'auto','random','custom','nndsvd','nndsvda','nndsvdar']), &
      'unknown NMF initializer')
    if(self%solver=='cd') call require(self%beta_loss==2,'NMF cd solver requires Frobenius beta_loss=2')
  end subroutine
  subroutine nmf_cd_data(x,nonnegative)
    real(dp), intent(in) :: x(:,:)
    logical,optional,intent(in)::nonnegative
    logical::check_positive
    check_positive=.true.
    if(present(nonnegative))check_positive=nonnegative
    call check_x(x)
    if(check_positive)call require(all(x>=0),'NMF requires nonnegative X')
    call require(maxval(abs(x))<=huge(1._dp)**(1._dp/3)/ &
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
  subroutine nmf_cd_solve(self,x,w,h,update_h,n_iter,violation,initial,converged,random_state)
    class(nmf), intent(in) :: self
    type(legacy_random_state),optional,intent(inout)::random_state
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
    if(present(random_state))then
      rng=random_state
    else
      call rng%seed(self%random_state)
    end if
    ht=transpose(h);initial=0;converged=.false.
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
    if(present(random_state))random_state=rng
  end subroutine
  subroutine nmf_cd_solve_sparse(self,x,w,h,update_h,n_iter,violation,initial,converged,random_state)
    class(nmf), intent(in) :: self
    type(legacy_random_state),optional,intent(inout)::random_state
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
    if(present(random_state))then
      rng=random_state
    else
      call rng%seed(self%random_state)
    end if
    ht=transpose(h);initial=0;converged=.false.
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
    if(present(random_state))random_state=rng
  end subroutine
  function nmf_factor_fit(self,x,w0,h0,random_state) result(w)
    class(nmf), intent(inout) :: self
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: w0(:,:),h0(:,:)
    real(dp), allocatable :: w(:,:),h(:,:)
    real(dp) :: l1w,l2w,l1h,l2h
    integer :: k,n,p
    call nmf_cd_data(x,nonnegative=self%solver/='cd'.or.self%init/='custom');n=size(x,1);p=size(x,2);k=self%n_components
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
    call nmf_initialize_factors(x,k,self%init,self%random_state,w,h,w0,h0,random_state)
    self%n_components_=k;self%n_features_in_=p
    self%cd_violation_=0;self%cd_initial_violation_=0
    self%mu_initial_error_=0;self%mu_error_=0;self%mu_previous_error_=0
    if(self%solver=='cd') then
      call nmf_cd_solve(self,x,w,h,.true.,self%n_iter_,self%cd_violation_,self%cd_initial_violation_,self%converged_,random_state)
      self%reconstruction_err_=sqrt(sum((x-matmul(w,h))**2))
    else
      call nmf_cd_regularization(self,n,p,l1w,l2w,l1h,l2h)
      call nmf_mu_solve(x,w,h,self%beta_loss,self%max_iter,self%tol,l1w,l2w,l1h,l2h,.true., &
        self%n_iter_,self%converged_,self%mu_initial_error_,self%mu_error_,self%mu_previous_error_)
      self%reconstruction_err_=self%mu_error_
    end if
    self%components_=h
  end function
  function nmf_factor_fit_sparse(self,x,w0,h0,random_state,source_data) result(w)
    class(nmf), intent(inout) :: self
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),optional,intent(in)::source_data(:)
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
    call nmf_initialize_factors(x,k,self%init,self%random_state,w,h,w0,h0,random_state)
    self%n_components_=k;self%n_features_in_=p
    self%cd_violation_=0;self%cd_initial_violation_=0
    self%mu_initial_error_=0;self%mu_error_=0;self%mu_previous_error_=0
    if(self%solver=='cd') then
      call nmf_cd_solve_sparse(self,x,w,h,.true.,self%n_iter_,self%cd_violation_,self%cd_initial_violation_,self%converged_,random_state)
      self%reconstruction_err_=nmf_sparse_error(x,w,h,2._dp)
    else
      call nmf_cd_regularization(self,n,p,l1w,l2w,l1h,l2h)
      call nmf_mu_solve(x,w,h,self%beta_loss,self%max_iter,self%tol,l1w,l2w,l1h,l2h,.true., &
        self%n_iter_,self%converged_,self%mu_initial_error_,self%mu_error_,self%mu_previous_error_,source_data)
      self%reconstruction_err_=self%mu_error_
    end if
    self%components_=h
  end function
  function nmf_factor_transform(self,x,n_iterations,random_state) result(w)
    class(nmf), intent(in) :: self
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), intent(in) :: x(:,:)
    integer, optional, intent(out) :: n_iterations
    real(dp), allocatable :: w(:,:),h(:,:)
    real(dp) :: violation,initial,l1w,l2w,l1h,l2h,last,previous
    logical :: converged
    integer :: n_iter
    call nmf_cd_data(x,nonnegative=self%solver/='cd')
    if(self%beta_loss<=0) call require(all(x>0),'NMF nonpositive beta requires strictly positive X')
    call require(size(x,2)==self%n_features_in_,'NMF query feature count mismatch')
    call require(all(ieee_is_finite(self%components_)),'NMF transform components must be finite')
    call require(all(self%components_>=0),'NMF transform components must be nonnegative')
    call require(maxval(self%components_)>0,'NMF transform components must not be all zero')
    allocate(w(size(x,1),self%n_components_));w=0;h=self%components_
    if(self%solver=='cd') then
      call nmf_cd_solve(self,x,w,h,.false.,n_iter,violation,initial,converged,random_state)
    else
      w=sqrt(sum(x)/real(size(x),dp)/self%n_components_)
      call nmf_cd_regularization(self,size(x,1),size(x,2),l1w,l2w,l1h,l2h)
      call nmf_mu_solve(x,w,h,self%beta_loss,self%max_iter,self%tol,l1w,l2w,l1h,l2h,.false., &
        n_iter,converged,initial,last,previous)
    end if
    if(present(n_iterations)) n_iterations=n_iter
  end function
  function nmf_factor_transform_sparse(self,x,n_iterations,random_state,source_data) result(w)
    class(nmf), intent(in) :: self
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),optional,intent(in)::source_data(:)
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
      call nmf_cd_solve_sparse(self,x,w,h,.false.,n_iter,violation,initial,converged,random_state)
    else
      w=sqrt(sum(x%data)/(real(x%n_rows,dp)*x%n_cols)/self%n_components_)
      call nmf_cd_regularization(self,x%n_rows,x%n_cols,l1w,l2w,l1h,l2h)
      call nmf_mu_solve(x,w,h,self%beta_loss,self%max_iter,self%tol,l1w,l2w,l1h,l2h,.false., &
        n_iter,converged,initial,last,previous,source_data)
    end if
    if(present(n_iterations)) n_iterations=n_iter
  end function
end module
