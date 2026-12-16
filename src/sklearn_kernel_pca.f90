! Dense/CSR kernel PCA. Reference: sklearn/decomposition/_kernel_pca.py (BSD-3-Clause).
module sklearn_kernel_pca
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use sklearn_common
  use sklearn_feature_name_helpers,only:component_feature_names
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  use sklearn_arpack,only:symmetric_arpack
  use sklearn_randomized_eigsh,only:randomized_eigsh,randomized_eigsh_result
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_sparse,only:csr_matrix
  use sklearn_kernel_dispatch,only:pairwise_kernels
  implicit none
  private
  public :: kernel_pca
  abstract interface
    function kernel_row(x,y)result(value)
      import dp
      real(dp),intent(in)::x(:),y(:)
      real(dp)::value
    end function
  end interface
  type :: kernel_pca
    integer :: n_components=0
    real(dp) :: degree=3
    integer :: iterated_power=-1,random_state=0,max_iter=0
    real(dp)::tol=0
    character(16)::eigen_solver='auto'
    integer::n_features_in_=0,n_samples_fit_=0
    logical::sparse_fit_=.false.
    type(csr_matrix),allocatable::x_fit_csr_
    real(dp) :: gamma=-1,coef0=1,gamma_=0,k_fit_all_=0
    real(dp) :: alpha=1
    logical :: remove_zero_eig=.false.,fit_inverse_transform=.false.
    character(16) :: kernel='linear'
    procedure(kernel_row),pointer,nopass::kernel_function=>null()
    real(dp), allocatable :: x_transformed_fit_(:,:),dual_coef_(:,:)
    real(dp), allocatable :: x_fit_(:,:),eigenvalues_(:),eigenvectors_(:,:),k_fit_rows_(:)
  contains
    procedure :: fit_dense=>kpca_fit,fit_csr
    procedure,private::fit_csc
    generic :: fit=>fit_dense,fit_csr,fit_csc
    procedure :: transform_dense=>kpca_transform,transform_csr
    procedure,private::transform_csc
    generic :: transform=>transform_dense,transform_csr,transform_csc
    procedure :: fit_transform_dense=>kpca_fit_transform,fit_transform_csr
    procedure,private::fit_transform_csc
    generic :: fit_transform=>fit_transform_dense,fit_transform_csr,fit_transform_csc
    procedure :: inverse_transform=>kpca_inverse_transform
    procedure :: get_feature_names_out=>kernelpca_names
  end type
contains
  function kernelpca_names(self,input_features)result(names)
    class(kernel_pca),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    character(:),allocatable::names(:)
    call require(allocated(self%eigenvalues_),'kernelpca is not fitted')
    names=component_feature_names('kernelpca',self%n_features_in_,size(self%eigenvalues_),input_features)
  end function
  function gram(self,x,y) result(k)
    class(kernel_pca), intent(in) :: self
    real(dp), intent(in) :: x(:,:),y(:,:)
    real(dp), allocatable :: k(:,:)
    select case(trim(self%kernel))
    case('linear','rbf','poly','polynomial','sigmoid','cosine')
      k=pairwise_kernels(x,y,metric=trim(self%kernel),gamma=self%gamma_,degree=self%degree, &
        coef0=self%coef0,filter_params=.true.)
    case('callable')
      call require(associated(self%kernel_function),'kernel PCA callable kernel is not associated')
      k=pairwise_kernels(x,y,metric=self%kernel_function)
    case('precomputed'); k=x
    case default; call require(.false.,'unknown kernel PCA kernel')
    end select
  end function
  subroutine check_sparse(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'kernel PCA sparse input must be nonempty')
    call require(all(ieee_is_finite(x%data)),'kernel PCA sparse input must be finite')
  end subroutine
  subroutine initialize_fit(self,n,p,has_random_state)
    class(kernel_pca),intent(inout)::self
    integer,intent(in)::n,p
    logical,intent(in)::has_random_state
    select case(trim(self%kernel))
    case('linear','rbf','poly','polynomial','sigmoid','cosine','precomputed')
    case('callable')
      call require(associated(self%kernel_function),'kernel PCA callable kernel is not associated')
    case default
      call require(.false.,'unknown kernel PCA kernel')
    end select
    call require(self%n_components>=0,'kernel PCA n_components must be nonnegative')
    call require(any(self%eigen_solver==[character(16)::'dense','randomized','arpack','auto']), &
      'unsupported kernel PCA eigen_solver')
    call require(ieee_is_finite(self%tol),'kernel PCA tol must be finite')
    call require(self%tol>=0,'kernel PCA tol must be nonnegative')
    call require(self%max_iter>=0,'kernel PCA max_iter must be positive or 0 for default')
    call require(self%iterated_power>=-1,'kernel PCA iterated_power must be nonnegative or -1 for auto')
    if(.not.has_random_state)call require(self%random_state>=0,'kernel PCA random_state must be nonnegative')
    call require(ieee_is_finite(self%alpha),'kernel PCA alpha must be finite and nonnegative')
    call require(self%alpha>=0,'kernel PCA alpha must be finite and nonnegative')
    call require(ieee_is_finite(self%gamma).and.ieee_is_finite(self%coef0),'kernel PCA controls must be finite')
    call require(ieee_is_finite(self%degree),'kernel PCA degree must be finite')
    call require(.not.(self%fit_inverse_transform.and.self%kernel=='precomputed'), &
      'kernel PCA inverse fitting does not support precomputed kernels')
    if(allocated(self%dual_coef_))deallocate(self%dual_coef_)
    if(allocated(self%x_transformed_fit_))deallocate(self%x_transformed_fit_)
    self%n_features_in_=p;self%n_samples_fit_=n;self%gamma_=self%gamma
    if(self%gamma_<0)self%gamma_=1._dp/p
    call require(self%gamma_>=0.and.self%degree>=0,'invalid kernel PCA parameters')
  end subroutine
  subroutine kpca_fit(self,x,random_state)
    class(kernel_pca),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    type(ieee_status_type)::status
    real(dp),allocatable::k(:,:)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call check_x(x);call initialize_fit(self,size(x,1),size(x,2),present(random_state))
    self%x_fit_=x;self%sparse_fit_=.false.
    if(allocated(self%x_fit_csr_))deallocate(self%x_fit_csr_)
    k=gram(self,x,x);call fit_kernel(self,k,random_state)
    if(self%fit_inverse_transform)call learn_inverse(self,x)
    call ieee_set_status(status)
  end subroutine
  subroutine fit_csr(self,x,random_state)
    class(kernel_pca),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    type(ieee_status_type)::status
    real(dp),allocatable::k(:,:)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call check_sparse(x);call initialize_fit(self,x%n_rows,x%n_cols,present(random_state))
    call require(self%kernel/='precomputed','kernel PCA precomputed inputs must be dense')
    call require(.not.self%fit_inverse_transform,'kernel PCA inverse fitting does not support sparse designs')
    self%x_fit_csr_=x;self%sparse_fit_=.true.
    if(allocated(self%x_fit_))deallocate(self%x_fit_)
    if(self%kernel=='callable')then
      k=pairwise_kernels(x,x,metric=self%kernel_function)
    else
      k=pairwise_kernels(x,x,metric=self%kernel,gamma=self%gamma_,degree=self%degree,coef0=self%coef0,filter_params=.true.)
    end if
    call fit_kernel(self,k,random_state)
    call ieee_set_status(status)
  end subroutine
  subroutine fit_kernel(self,k,random_state)
    class(kernel_pca),intent(inout)::self
    real(dp),intent(inout)::k(:,:)
    real(dp),allocatable::values(:),vectors(:,:),initial(:)
    type(randomized_eigsh_result)::randomized
    integer,allocatable::order(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    type(legacy_random_state),target::rng
    type(legacy_random_state),pointer::active
    integer::n,c,j,p,info
    character(16)::solver
    character(96)::message
    real(dp)::largest,negative_limit
    n=self%n_samples_fit_;call check_x(k)
    call require(all(shape(k)==[n,n]),'precomputed kernel must be square')
    call require(maxval(abs(k-transpose(k)))<=1.e-10_dp*max(1._dp,maxval(abs(k))), &
      'kernel PCA requires a symmetric training kernel')
    self%k_fit_rows_=sum(k,dim=1)/n; self%k_fit_all_=sum(self%k_fit_rows_)/n
    k=k-spread(self%k_fit_rows_,1,n)-spread(sum(k,dim=2)/n,2,n)+self%k_fit_all_
    c=self%n_components; if(c==0) c=n
    c=min(c,n)
    solver=self%eigen_solver
    if(solver=='auto')then
      solver='dense'
      if(n>200.and.c<10)solver='arpack'
    end if
    if(present(random_state))then
      active=>random_state
    else
      call rng%seed(self%random_state);active=>rng
    end if
    if(solver=='arpack')then
      ! Source creates v0 even when eigsh falls back to dense at full width.
      allocate(initial(n))
      do j=1,n
        initial(j)=2*active%uniform()-1
      end do
    end if
    if(solver=='arpack'.and.c<n)then
      if(self%max_iter==0)then
        call symmetric_arpack(n,c,multiply,initial,values,vectors,self%tol,info,selection='LA')
      else
        call symmetric_arpack(n,c,multiply,initial,values,vectors,self%tol,info,selection='LA',max_iter=self%max_iter)
      end if
      write(message,'(A,I0)')'kernel PCA ARPACK iteration/extraction failed with info=',info
      call require(info==0,trim(message))
    else if(solver=='randomized')then
      if(self%iterated_power==-1)then
        randomized=randomized_eigsh(k,c,random_state=active)
      else
        randomized=randomized_eigsh(k,c,n_iter=self%iterated_power,random_state=active)
      end if
      call move_alloc(randomized%eigenvalues,values)
      call move_alloc(randomized%eigenvectors,vectors)
    else
      allocate(values(n),vectors(n,n));call symmetric_eigen(k,values,vectors)
    end if
    largest=maxval(values(:c))
    call require(largest>=0,'kernel PCA selected only negative eigenvalues')
    negative_limit=max(1.e-10_dp,largest*1.e-5_dp)
    call require(minval(values(:c))>=-negative_limit,'kernel PCA selected significant negative eigenvalues')
    where(values<max(largest*1.e-12_dp,0._dp)) values=0
    order=argsort(values(:c));order=order(c:1:-1)
    values(:c)=values(order);vectors(:,:c)=vectors(:,order)
    if(self%remove_zero_eig.or.self%n_components==0) c=count(values(:c)>0)
    self%eigenvalues_=values(:c); self%eigenvectors_=vectors(:,:c)
    do j=1,c
      p=maxloc(abs(self%eigenvectors_(:,j)),dim=1)
      if(self%eigenvectors_(p,j)<0) self%eigenvectors_(:,j)=-self%eigenvectors_(:,j)
    end do
  contains
    subroutine multiply(input,output)
      real(dp),intent(in)::input(:)
      real(dp),intent(out)::output(:)
      output=matmul(k,input)
    end subroutine
  end subroutine
  subroutine learn_inverse(self,x)
    class(kernel_pca),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::k(:,:),l(:,:),upper(:,:)
    integer::n,j
    n=size(x,1)
    self%x_transformed_fit_=self%eigenvectors_*spread(sqrt(self%eigenvalues_),1,n)
    call check_x(self%x_transformed_fit_)
    k=gram(self,self%x_transformed_fit_,self%x_transformed_fit_)
    call check_x(k)
    do j=1,n
      k(j,j)=k(j,j)+self%alpha
    end do
    l=cholesky_factor(k);upper=transpose(l)
    allocate(self%dual_coef_(n,size(x,2)))
    do j=1,size(x,2)
      self%dual_coef_(:,j)=solve_upper(upper,solve_lower(l,x(:,j)))
    end do
    call check_x(self%dual_coef_)
  end subroutine
  function kpca_inverse_transform(self,z) result(x)
    class(kernel_pca), intent(in) :: self
    real(dp), intent(in) :: z(:,:)
    real(dp), allocatable :: x(:,:),k(:,:)
    call require(self%fit_inverse_transform,'kernel PCA inverse fitting was not enabled')
    call require(allocated(self%dual_coef_),'kernel PCA inverse model is not fitted')
    call check_x(z)
    call require(size(z,2)==size(self%x_transformed_fit_,2),'kernel PCA inverse component count mismatch')
    k=gram(self,z,self%x_transformed_fit_)
    call check_x(k)
    x=matmul(k,self%dual_coef_)
  end function
  function kpca_transform(self,x) result(z)
    class(kernel_pca), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:),k(:,:),scaled(:,:)
    integer :: n,j
    call require(allocated(self%eigenvalues_),'kernel PCA is not fitted')
    call check_x(x); n=self%n_samples_fit_
    if(self%kernel=='precomputed') then
      call require(size(x,2)==n,'kernel PCA precomputed query width mismatch')
    else
      call require(size(x,2)==self%n_features_in_,'kernel PCA feature count mismatch')
    end if
    if(self%sparse_fit_)then
      if(self%kernel=='callable')then
        call require(associated(self%kernel_function),'kernel PCA callable kernel is not associated')
        k=pairwise_kernels(x,self%x_fit_csr_,metric=self%kernel_function)
      else
        k=pairwise_kernels(x,self%x_fit_csr_,metric=self%kernel,gamma=self%gamma_,degree=self%degree, &
          coef0=self%coef0,filter_params=.true.)
      end if
    else
      k=gram(self,x,self%x_fit_)
    end if
    z=project_kernel(self,k)
  end function
  function transform_csr(self,x)result(z)
    class(kernel_pca),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::z(:,:),k(:,:)
    integer::width
    call require(allocated(self%eigenvalues_),'kernel PCA is not fitted');call check_sparse(x)
    call require(self%kernel/='precomputed','kernel PCA precomputed queries must be dense')
    width=self%n_features_in_;if(self%kernel=='precomputed')width=self%n_samples_fit_
    call require(x%n_cols==width,'kernel PCA sparse query width mismatch')
    if(self%kernel=='callable')then
      call require(associated(self%kernel_function),'kernel PCA callable kernel is not associated')
      if(self%sparse_fit_)then
        k=pairwise_kernels(x,self%x_fit_csr_,metric=self%kernel_function)
      else
        k=pairwise_kernels(x,self%x_fit_,metric=self%kernel_function)
      end if
    else if(self%sparse_fit_)then
      k=pairwise_kernels(x,self%x_fit_csr_,metric=self%kernel,gamma=self%gamma_,degree=self%degree, &
        coef0=self%coef0,filter_params=.true.)
    else
      k=pairwise_kernels(x,self%x_fit_,metric=self%kernel,gamma=self%gamma_,degree=self%degree, &
        coef0=self%coef0,filter_params=.true.)
    end if
    z=project_kernel(self,k)
  end function
  function project_kernel(self,raw)result(z)
    class(kernel_pca),intent(in)::self
    real(dp),intent(in)::raw(:,:)
    real(dp),allocatable::z(:,:),k(:,:),scaled(:,:)
    integer::n,j
    call check_x(raw)
    n=self%n_samples_fit_;k=raw
    k=k-spread(self%k_fit_rows_,1,size(k,1))-spread(sum(k,dim=2)/n,2,n)+self%k_fit_all_
    scaled=self%eigenvectors_
    do j=1,size(self%eigenvalues_)
      if(self%eigenvalues_(j)>0) then
        scaled(:,j)=scaled(:,j)/sqrt(self%eigenvalues_(j))
      else
        scaled(:,j)=0
      end if
    end do
    z=matmul(k,scaled)
  end function
  function fit_transform_csr(self,x,random_state)result(z)
    class(kernel_pca),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::z(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call self%fit(x,random_state)
    z=self%eigenvectors_*spread(sqrt(self%eigenvalues_),1,x%n_rows)
    call ieee_set_status(status)
  end function
  function kpca_fit_transform(self,x,random_state) result(z)
    class(kernel_pca), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call self%fit(x,random_state)
    z=self%eigenvectors_*spread(sqrt(self%eigenvalues_),1,size(x,1))
    call ieee_set_status(status)
  end function
  subroutine fit_csc(self,x,random_state)
    class(kernel_pca),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    call self%fit(csr_from_csc(x),random_state)
  end subroutine
  function transform_csc(self,x)result(z)
    class(kernel_pca),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::z(:,:)
    z=self%transform(csr_from_csc(x))
  end function
  function fit_transform_csc(self,x,random_state)result(z)
    class(kernel_pca),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),allocatable::z(:,:)
    z=self%fit_transform(csr_from_csc(x),random_state)
  end function
end module
