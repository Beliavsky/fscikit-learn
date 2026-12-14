! FastICA fixed-point solvers adapted from sklearn/decomposition/_fastica.py.
! See THIRD_PARTY_NOTICES.md for the retained BSD-3-Clause attribution.
module sklearn_fast_ica
  use sklearn_ica_factorization,only:ica_svd_whitening,ica_mixing_inverse
  use sklearn_common
  use sklearn_feature_name_helpers,only:component_feature_names
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_kernel_dispatch,only:kernel_blas_dot
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public :: fast_ica,fastica,fastica_result,fastica_contrast
  interface fastica
    module procedure fastica_seeded,fastica_state
  end interface
  abstract interface
    subroutine fastica_contrast(x,g,gprime)
      import dp
      real(dp),intent(in)::x(:,:)
      real(dp),intent(out)::g(:,:),gprime(:)
    end subroutine
  end interface
  type::fastica_result
    real(dp),allocatable::whitening(:,:),unmixing(:,:),sources(:,:),mean(:)
    integer::n_iter=0
    logical::converged=.false.
  end type
  type :: fast_ica
    integer :: n_components=0,max_iter=200,random_state=0,n_iter_=0
    character(24) :: algorithm='parallel',whiten='unit-variance',fun='logcosh'
    character(8)::whiten_solver='svd'
    real(dp) :: tol=1.e-4_dp,alpha=1._dp
    logical :: converged_=.false.
    real(dp), allocatable :: w_init(:,:),components_(:,:),mixing_(:,:),whitening_(:,:),mean_(:)
    real(dp),allocatable::unmixing_(:,:)
    procedure(fastica_contrast),pointer,nopass::contrast_proc=>null()
  contains
    procedure :: fit=>ica_fit
    procedure :: fit_transform=>ica_fit_transform
    procedure :: transform=>ica_transform
    procedure :: inverse_transform=>ica_inverse
    procedure :: get_feature_names_out=>fastica_names
  end type
contains
  function fastica_names(self,input_features)result(names)
    class(fast_ica),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    character(:),allocatable::names(:)
    call require(allocated(self%components_),'fastica is not fitted')
    names=component_feature_names('fastica',size(self%components_,2),size(self%components_,1),input_features)
  end function
  recursive real(dp)function numpy_sum(a)result(v)
    ! NumPy 2.2.6 pairwise reduction, retained NumPy BSD notice.
    real(dp),intent(in)::a(:)
    real(dp)::lane(8)
    integer::n,i,j,whole,split
    n=size(a);v=-0._dp
    if(n<8)then
      do i=1,n
        v=v+a(i)
      end do
    else if(n<=128)then
      lane=a(:8);whole=n-mod(n,8)
      do i=9,whole,8
        do j=1,8
          lane(j)=lane(j)+a(i+j-1)
        end do
      end do
      v=((lane(1)+lane(2))+(lane(3)+lane(4)))+((lane(5)+lane(6))+(lane(7)+lane(8)))
      do i=whole+1,n
        v=v+a(i)
      end do
    else
      split=n/2;split=split-mod(split,8);v=numpy_sum(a(:split))+numpy_sum(a(split+1:))
    end if
  end function
  function product(a,b)result(c)
    real(dp),intent(in)::a(:,:),b(:,:)
    real(dp)::c(size(a,1),size(b,2))
    integer::i,j
    do j=1,size(b,2)
      do i=1,size(a,1)
        c(i,j)=kernel_blas_dot(a(i,:),b(:,j),size(a,1),size(b,2),i,j)
      end do
    end do
  end function
  real(dp)function row_inner(a,b)result(value)
    ! NumPy einsum two-lane real64 sum-of-products kernel (retained NumPy notice).
    real(dp),intent(in)::a(:),b(:)
    real(dp)::left,right
    integer::i
    left=0;right=0
    do i=1,size(a)-1,2
      left=left+a(i)*b(i);right=right+a(i+1)*b(i+1)
    end do
    if(mod(size(a),2)==1)left=left+a(size(a))*b(size(a))
    value=left+right
  end function
  function fastica_seeded(x,n_components,algorithm,whiten,fun,alpha,max_iter,tol,w_init,whiten_solver, &
      random_state,compute_sources,contrast_proc)result(fit)
    real(dp),intent(in)::x(:,:)
    integer,optional,intent(in)::n_components,max_iter,random_state
    real(dp),optional,intent(in)::alpha,tol,w_init(:,:)
    character(*),optional,intent(in)::algorithm,whiten,fun,whiten_solver
    logical,optional,intent(in)::compute_sources
    procedure(fastica_contrast),optional::contrast_proc
    type(fastica_result)::fit
    fit=fastica_impl(x,n_components,algorithm,whiten,fun,alpha,max_iter,tol,w_init,whiten_solver, &
      random_state,compute_sources,contrast_proc)
  end function
  function fastica_state(x,n_components,algorithm,whiten,fun,alpha,max_iter,tol,w_init,whiten_solver, &
      random_state,compute_sources,contrast_proc)result(fit)
    real(dp),intent(in)::x(:,:)
    integer,optional,intent(in)::n_components,max_iter
    type(legacy_random_state),intent(inout)::random_state
    real(dp),optional,intent(in)::alpha,tol,w_init(:,:)
    character(*),optional,intent(in)::algorithm,whiten,fun,whiten_solver
    logical,optional,intent(in)::compute_sources
    procedure(fastica_contrast),optional::contrast_proc
    type(fastica_result)::fit
    fit=fastica_impl(x,n_components,algorithm,whiten,fun,alpha,max_iter,tol,w_init,whiten_solver, &
      compute_sources=compute_sources,contrast_proc=contrast_proc,state=random_state)
  end function
  function fastica_impl(x,n_components,algorithm,whiten,fun,alpha,max_iter,tol,w_init,whiten_solver, &
      random_state,compute_sources,contrast_proc,state)result(fit)
    real(dp),intent(in)::x(:,:)
    integer,optional,intent(in)::n_components,max_iter,random_state
    type(legacy_random_state),optional,intent(inout)::state
    real(dp),optional,intent(in)::alpha,tol,w_init(:,:)
    character(*),optional,intent(in)::algorithm,whiten,fun,whiten_solver
    logical,optional,intent(in)::compute_sources
    procedure(fastica_contrast),optional::contrast_proc
    type(fastica_result)::fit
    type(fast_ica)::model
    logical::compute
    type(ieee_status_type)::status
    call ieee_get_status(status)
    call ieee_set_halting_mode(ieee_all,.false.)
    if(present(n_components))model%n_components=n_components
    if(present(max_iter))model%max_iter=max_iter
    if(present(random_state))model%random_state=random_state
    if(present(alpha))model%alpha=alpha
    if(present(tol))model%tol=tol
    if(present(w_init))model%w_init=w_init
    if(present(algorithm))model%algorithm=algorithm
    if(present(whiten))model%whiten=whiten
    if(present(fun))model%fun=fun
    if(present(whiten_solver))model%whiten_solver=whiten_solver
    if(present(contrast_proc))model%contrast_proc=>contrast_proc
    compute=.true.;if(present(compute_sources))compute=compute_sources
    call model%fit(x,random_state=state)
    fit%unmixing=model%unmixing_;fit%n_iter=model%n_iter_;fit%converged=model%converged_
    if(allocated(model%whitening_))then
      fit%whitening=model%whitening_;fit%mean=model%mean_
    end if
    ! sklearn 1.6.1 retains unit-variance sources even when compute_sources=False.
    if(compute.or.model%whiten=='unit-variance')fit%sources=model%transform(x)
    call ieee_set_status(status)
  end function
  function decorrelate(w) result(out)
    real(dp), intent(in) :: w(:,:)
    real(dp) :: out(size(w,1),size(w,2)),d(size(w,1)),v(size(w,1),size(w,1))
    call require(all(ieee_is_finite(w)),'FastICA fixed-point matrix must be finite')
    out=product(w,transpose(w))
    call require(all(ieee_is_finite(out)),'FastICA decorrelation Gram matrix must be finite')
    call symmetric_eigen(out,d,v)
    ! scipy.linalg.eigh supplies ascending eigenpairs to the decorrelation products.
    d=d(size(d):1:-1);v=v(:,size(d):1:-1)
    d=max(d,tiny(1._dp))
    out=product(v*spread(1/sqrt(d),1,size(d)),product(transpose(v),w))
  end function
  subroutine contrast(self,z,g,gprime)
    class(fast_ica), intent(in) :: self
    real(dp), intent(in) :: z(:,:)
    real(dp), intent(out) :: g(:,:),gprime(:)
    integer::i
    if(associated(self%contrast_proc))then
      call self%contrast_proc(z,g,gprime);return
    end if
    select case(trim(self%fun))
    case('logcosh')
      g=tanh(self%alpha*z)
      do i=1,size(z,1)
        gprime(i)=numpy_sum(self%alpha*(1-g(i,:)*g(i,:)))/size(z,2)
      end do
    case('exp')
      g=exp(-z*z/2)
      do i=1,size(z,1)
        gprime(i)=numpy_sum((1-z(i,:)*z(i,:))*g(i,:))/size(z,2)
      end do
      g=z*g
    case('cube')
      g=z**3
      do i=1,size(z,1)
        gprime(i)=numpy_sum(3*z(i,:)*z(i,:))/size(z,2)
      end do
    end select
  end subroutine
  subroutine ica_fit(self,x,random_state)
    class(fast_ica),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    type(ieee_status_type)::status
    call ieee_get_status(status)
    call ieee_set_halting_mode(ieee_all,.false.)
    call ica_fit_core(self,x,random_state)
    call ieee_set_status(status)
  end subroutine
  subroutine ica_fit_core(self,x,random_state,fit_sources)
    class(fast_ica), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),allocatable,optional,intent(out)::fit_sources(:,:)
    real(dp), allocatable :: xc(:,:),s(:),v(:,:),white(:,:),w(:,:),next(:,:),g(:,:),gp(:)
    real(dp), allocatable :: z(:,:),sources(:,:),a(:,:),row(:,:),newrow(:,:)
    real(dp) :: lim,norm,scale
    integer :: n,p,k,i,j,it,l
    logical :: whitening,done
    type(legacy_random_state)::rng
    call check_x(x); n=size(x,1); p=size(x,2)
    call require(n>=2,'FastICA requires at least two samples')
    if(.not.present(random_state))call require(self%random_state>=0,'FastICA random_state must be nonnegative')
    call require(self%whiten_solver=='svd'.or.self%whiten_solver=='eigh','invalid FastICA whiten_solver')
    call require(self%n_components>=0,'invalid FastICA n_components')
    call require(self%max_iter>0,'invalid FastICA max_iter')
    call require(ieee_is_finite(self%tol).and.self%tol>=0,'invalid FastICA tolerance')
    call require(ieee_is_finite(self%alpha).and.self%alpha>=1.and.self%alpha<=2,'invalid FastICA alpha')
    call require(self%algorithm=='parallel'.or.self%algorithm=='deflation','invalid FastICA algorithm')
    call require(associated(self%contrast_proc).or.self%fun=='logcosh'.or.self%fun=='exp'.or. &
      self%fun=='cube','invalid FastICA contrast')
    call require(self%whiten=='unit-variance'.or.self%whiten=='arbitrary-variance'.or. &
      self%whiten=='none','invalid FastICA whitening')
    whitening=self%whiten/='none'; k=self%n_components
    if(k==0) k=min(n,p)
    k=min(k,min(n,p))
    if(.not.whitening) then
      call require(n>=p,'FastICA unwhitened input requires samples >= features')
      k=p
    end if
    self%mean_=spread(0._dp,1,p); xc=x
    if(allocated(self%whitening_)) deallocate(self%whitening_)
    if(whitening) then
      self%mean_=sum(x,dim=1)/n
      if(p==1)self%mean_(1)=numpy_sum(x(:,1))/n
      xc=x-spread(self%mean_,1,n)
      if(self%whiten_solver=='svd')then
        self%whitening_=ica_svd_whitening(xc,k)
      else
        allocate(s(p),v(p,p))
        a=product(transpose(xc),x)
        do j=1,p
          do i=1,j-1
            a(i,j)=a(j,i)
          end do
        end do
        call require(all(ieee_is_finite(a)),'FastICA whitening covariance must be finite')
        call symmetric_eigen(a,s,v)
        s=sqrt(max(s,10*epsilon(1._dp)))
        deallocate(a)
      end if
      if(self%whiten_solver=='eigh')then
        do j=1,k
          if(v(1,j)<0) v(:,j)=-v(:,j)
          if(v(1,j)==0)v(:,j)=0
        end do
        self%whitening_=transpose(v(:,:k))/spread(s(:k),2,p)
        deallocate(s,v)
      end if
      white=product(self%whitening_,transpose(xc))*sqrt(real(n,dp))
    else
      white=transpose(x)
    end if
    if(allocated(self%w_init)) then
      call require(all(shape(self%w_init)==[k,k]),'FastICA w_init shape mismatch')
      call require(all(ieee_is_finite(self%w_init)),'FastICA w_init must be finite')
      w=self%w_init
    else
      if(.not.present(random_state))call rng%seed(self%random_state)
      allocate(w(k,k))
      do i=1,k
        do j=1,k
          if(present(random_state))then
            w(i,j)=random_state%normal()
          else
            w(i,j)=rng%normal()
          end if
        end do
      end do
    end if
    allocate(next(k,k),g(k,n),gp(k)); self%converged_=.false.; self%n_iter_=0
    if(self%algorithm=='parallel') then
      w=decorrelate(w)
      do it=1,self%max_iter
        z=product(w,white); call contrast(self,z,g,gp)
        next=decorrelate(product(g,transpose(white))/n-spread(gp,2,k)*w)
        lim=0
        do i=1,k
          lim=max(lim,abs(abs(row_inner(next(i,:),w(i,:)))-1))
        end do
        w=next
        self%n_iter_=it
        if(lim<self%tol) then
          self%converged_=.true.; exit
        end if
      end do
    else
      next=0; done=.true.; allocate(row(1,k),newrow(1,k))
      do j=1,k
        row(1,:)=w(j,:); norm=sqrt(sum(row**2))
        call require(norm>tiny(1._dp),'FastICA zero initial vector'); row=row/norm
        do it=1,self%max_iter
          z=product(row,white); call contrast(self,z,g(:1,:),gp(:1))
          do i=1,k
            newrow(1,i)=numpy_sum(white(i,:)*g(1,:))/n-gp(1)*row(1,i)
          end do
          if(j>1)newrow=newrow-product(product(newrow,transpose(next(:j-1,:))),next(:j-1,:))
          norm=sqrt(sum(newrow**2))
          call require(norm>tiny(1._dp),'FastICA degenerate fixed-point vector')
          newrow=newrow/norm; lim=abs(abs(sum(newrow*row))-1); row=newrow
          if(lim<self%tol) exit
        end do
        self%n_iter_=max(self%n_iter_,min(it,self%max_iter)); done=done.and.lim<self%tol
        next(j,:)=row(1,:)
      end do
      w=next; self%converged_=done
    end if
    if(whitening) then
      if(self%whiten=='unit-variance'.or.present(fit_sources))then
        ! NumPy multi_dot chooses the cheaper product; ties use W @ (K @ XT).
        if(p<n)then
          sources=transpose(product(product(w,self%whitening_),transpose(xc)))
        else
          sources=transpose(product(w,product(self%whitening_,transpose(xc))))
        end if
      end if
      if(self%whiten=='unit-variance') then
        do j=1,k
          scale=sqrt(numpy_sum((sources(:,j)-numpy_sum(sources(:,j))/n)**2)/n)
          call require(scale>tiny(1._dp),'FastICA zero source variance')
          sources(:,j)=sources(:,j)/scale
          w(j,:)=w(j,:)/scale
        end do
      end if
      self%components_=product(w,self%whitening_)
    else
      self%components_=w
      if(present(fit_sources))sources=transpose(product(w,transpose(x)))
    end if
    if(present(fit_sources))fit_sources=sources
    self%unmixing_=w
    call require(all(ieee_is_finite(self%components_)),'FastICA fitted components must be finite')
    self%mixing_=ica_mixing_inverse(self%components_)
  end subroutine
  function ica_transform(self,x) result(z)
    class(fast_ica), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call require(allocated(self%components_),'FastICA is not fitted')
    call check_xy(transpose(x),size(self%components_,2))
    z=matmul(x-spread(self%mean_,1,size(x,1)),transpose(self%components_))
  end function
  function ica_inverse(self,z) result(x)
    class(fast_ica), intent(in) :: self
    real(dp), intent(in) :: z(:,:)
    real(dp), allocatable :: x(:,:)
    call require(allocated(self%components_),'FastICA is not fitted')
    call check_xy(transpose(z),size(self%components_,1))
    x=matmul(z,transpose(self%mixing_))+spread(self%mean_,1,size(z,1))
  end function
  function ica_fit_transform(self,x,random_state) result(z)
    class(fast_ica), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: z(:,:)
    type(ieee_status_type)::status
    call ieee_get_status(status)
    call ieee_set_halting_mode(ieee_all,.false.)
    call ica_fit_core(self,x,random_state,fit_sources=z)
    call ieee_set_status(status)
  end function
end module
