! sklearn 1.6.1 utils/extmath.py randomized_svd/range_finder defaults (BSD).
! Native pivoted LU, Householder QR and existing Jacobi SVD; no SciPy runtime.
module sklearn_randomized_svd_core
  use sklearn_common, only: dp,require,dense_svd,check_x
  use sklearn_legacy_rng, only: legacy_random_state
  use sklearn_sparse, only: csr_matrix
  use,intrinsic::iso_fortran_env,only:int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: randomized_svd,randomized_range_core
  ! Internal QR helper shared with the ARPACK posterior SVD adapter.
  public :: qr_basis
  interface randomized_range_core
    module procedure range_dense,range_sparse
  end interface
  interface randomized_svd
    module procedure randomized_svd_dense,randomized_svd_sparse
  end interface
contains
  function range_dense(x,range_size,n_iter,rng,power_iteration_normalizer) result(q)
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::range_size,n_iter
    type(legacy_random_state),intent(inout)::rng
    character(*),optional,intent(in)::power_iteration_normalizer
    real(dp),allocatable::q(:,:)
    call require(all(ieee_is_finite(x)),'randomized range input must be finite')
    q=range_body(size(x,1),size(x,2),range_size,n_iter,rng,power_iteration_normalizer,x=x)
  end function
  function range_sparse(x,range_size,n_iter,rng,power_iteration_normalizer) result(q)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::range_size,n_iter
    type(legacy_random_state),intent(inout)::rng
    character(*),optional,intent(in)::power_iteration_normalizer
    real(dp),allocatable::q(:,:)
    call x%validate()
    call require(all(ieee_is_finite(x%data)),'randomized range input must be finite')
    q=range_body(x%n_rows,x%n_cols,range_size,n_iter,rng,power_iteration_normalizer,sparse_x=x)
  end function
  function range_body(n_rows,n_cols,range_size,n_iter,rng,power_iteration_normalizer,x,sparse_x) result(q)
    integer,intent(in)::n_rows,n_cols,range_size,n_iter
    type(legacy_random_state),intent(inout)::rng
    character(*),optional,intent(in)::power_iteration_normalizer
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::sparse_x
    real(dp),allocatable::q(:,:),next(:,:)
    character(:),allocatable::normalizer
    integer::i,j,step
    call require(range_size>=0,'randomized range size must be nonnegative')
    call require(int(n_cols,int64)*range_size<=huge(0),'randomized range sample exceeds native array range')
    allocate(q(n_cols,range_size))
    do i=1,n_cols
      do j=1,range_size
        q(i,j)=rng%normal()
      end do
    end do
    normalizer='auto';if(present(power_iteration_normalizer))normalizer=power_iteration_normalizer
    ! This undecorated Source function treats unknown names as no normalization
    ! and negative iteration counts as an empty Python range.
    if(normalizer=='auto'.and.len(normalizer)==4)then
      normalizer='LU';if(n_iter<=2)normalizer='none'
    end if
    do step=1,max(0,n_iter)
      if(present(x))then
        next=matmul(x,q)
      else
        next=csr_product(sparse_x,q,.false.)
      end if
      call normalize_range(next,normalizer,q)
      if(present(x))then
        next=matmul(transpose(x),q)
      else
        next=csr_product(sparse_x,q,.true.)
      end if
      call normalize_range(next,normalizer,q)
    end do
    if(present(x))then
      next=matmul(x,q)
    else
      next=csr_product(sparse_x,q,.false.)
    end if
    q=qr_basis(next,source_reflector=.true.)
  end function
  subroutine normalize_range(a,normalizer,q)
    real(dp),intent(in)::a(:,:)
    character(*),intent(in)::normalizer
    real(dp),allocatable,intent(out)::q(:,:)
    if(normalizer=='LU'.and.len(normalizer)==2)then
      q=lu_basis(a)
    else if(normalizer=='QR'.and.len(normalizer)==2)then
      q=qr_basis(a,source_reflector=.true.)
    else
      q=a
    end if
  end subroutine
  function lu_basis(a) result(basis)
    real(dp), intent(in) :: a(:,:)
    real(dp), allocatable :: basis(:,:),work(:,:),row(:)
    integer :: permutation(size(a,1)),m,n,r,j,i,p,temp
    m=size(a,1); n=size(a,2); r=min(m,n); work=a; permutation=[(i,i=1,m)]
    do j=1,r
      p=j-1+maxloc(abs(work(j:,j)),dim=1)
      if(p/=j) then
        row=work(j,:); work(j,:)=work(p,:); work(p,:)=row
        temp=permutation(j); permutation(j)=permutation(p); permutation(p)=temp
      end if
      if(work(j,j)==0) cycle
      do i=j+1,m
        work(i,j)=work(i,j)/work(j,j)
        work(i,j+1:)=work(i,j+1:)-work(i,j)*work(j,j+1:)
      end do
    end do
    allocate(basis(m,r)); basis=0
    do j=1,r
      basis(permutation(j),j)=1
      do i=j+1,m
        basis(permutation(i),j)=work(i,j)
      end do
    end do
  end function
  function qr_basis(a,source_reflector) result(q)
    real(dp), intent(in) :: a(:,:)
    logical,optional,intent(in)::source_reflector
    real(dp), allocatable :: q(:,:),work(:,:),vectors(:,:),v(:),product(:),tau(:)
    real(dp) :: norm,beta,first
    integer :: m,n,r,j,i
    m=size(a,1); n=size(a,2); r=min(m,n); work=a
    allocate(vectors(m,r),tau(r),q(m,r)); vectors=0; tau=0; q=0
    do j=1,r
      v=work(j:,j)
      if(present(source_reflector))then
        if(source_reflector)then
          ! LAPACK D(LARFG) leaves an already triangular column unchanged.
          ! This includes a scalar column and preserves Source QR signs.
          if(all(v(2:)==0))cycle
        end if
      end if
      norm=sqrt(sum(v*v)); first=v(1)
      if(norm==0) cycle
      beta=-sign(norm,first); v(1)=first-beta; v=v/v(1); tau(j)=(beta-first)/beta
      vectors(j:,j)=v
      product=matmul(v,work(j:,j:)); work(j:,j:)=work(j:,j:)-tau(j)*spread(v,2,n-j+1)*spread(product,1,m-j+1)
    end do
    do j=1,r
      q(j,j)=1
    end do
    do j=r,1,-1
      if(tau(j)==0) cycle
      product=matmul(vectors(j:,j),q(j:,:))
      q(j:,:)=q(j:,:)-tau(j)*spread(vectors(j:,j),2,r)*spread(product,1,m-j+1)
    end do
  end function
  subroutine randomized_svd_dense(x,k,rng,s,u,vt,n_iter,n_oversamples,power_iteration_normalizer,flip_sign, &
      transpose_input,source_contract,allow_zero)
    real(dp), intent(in) :: x(:,:)
    integer, intent(in) :: k
    integer, optional, intent(in) :: n_iter,n_oversamples
    character(*), optional, intent(in) :: power_iteration_normalizer
    logical, optional, intent(in) :: flip_sign
    logical,optional,intent(in)::transpose_input,source_contract,allow_zero
    type(legacy_random_state), intent(inout) :: rng
    real(dp), allocatable, intent(out) :: s(:),u(:,:),vt(:,:)
    if(present(source_contract))then
      if(source_contract)then
        call require(all(ieee_is_finite(x)),'randomized SVD input must be finite')
      else
        call check_x(x)
      end if
    else
      call check_x(x)
    end if
    call randomized_svd_body(size(x,1),size(x,2),k,rng,s,u,vt,n_iter,n_oversamples, &
      power_iteration_normalizer,flip_sign,transpose_input,source_contract,allow_zero,x=x)
  end subroutine
  subroutine randomized_svd_sparse(x,k,rng,s,u,vt,n_iter,n_oversamples,power_iteration_normalizer,flip_sign, &
      transpose_input,source_contract,allow_zero)
    type(csr_matrix), intent(in) :: x
    integer, intent(in) :: k
    integer, optional, intent(in) :: n_iter,n_oversamples
    character(*), optional, intent(in) :: power_iteration_normalizer
    logical, optional, intent(in) :: flip_sign
    logical,optional,intent(in)::transpose_input,source_contract,allow_zero
    type(legacy_random_state), intent(inout) :: rng
    real(dp), allocatable, intent(out) :: s(:),u(:,:),vt(:,:)
    call x%validate()
    if(present(source_contract))then
      if(.not.source_contract)call require(x%n_rows>0.and.x%n_cols>0,'randomized SVD CSR shape must be nonempty')
    else
      call require(x%n_rows>0.and.x%n_cols>0,'randomized SVD CSR shape must be nonempty')
    end if
    call require(all(ieee_is_finite(x%data)),'randomized SVD CSR data must be finite')
    call randomized_svd_body(x%n_rows,x%n_cols,k,rng,s,u,vt,n_iter,n_oversamples, &
      power_iteration_normalizer,flip_sign,transpose_input,source_contract,allow_zero,sparse_x=x)
  end subroutine
  function csr_product(x,right,transposed) result(product)
    type(csr_matrix), intent(in) :: x
    real(dp), intent(in) :: right(:,:)
    logical, intent(in) :: transposed
    real(dp), allocatable :: product(:,:)
    integer :: i,j,e
    if(.not.transposed) then
      product=x%matmul(right)
    else
      call require(size(right,1)==x%n_rows,'CSR transpose product dimension mismatch')
      allocate(product(x%n_cols,size(right,2)));product=0
      do j=1,size(right,2)
        do i=1,x%n_rows
          do e=x%indptr(i),x%indptr(i+1)-1
            product(x%indices(e),j)=product(x%indices(e),j)+x%data(e)*right(i,j)
          end do
        end do
      end do
    end if
  end function
  subroutine randomized_svd_body(n_rows,n_cols,k,rng,s,u,vt,n_iter,n_oversamples,power_iteration_normalizer,flip_sign, &
      transpose_input,source_contract,allow_zero,x,sparse_x)
    real(dp), optional, intent(in) :: x(:,:)
    type(csr_matrix), optional, intent(in) :: sparse_x
    integer, intent(in) :: n_rows,n_cols
    integer, intent(in) :: k
    integer, optional, intent(in) :: n_iter,n_oversamples
    character(*), optional, intent(in) :: power_iteration_normalizer
    logical, optional, intent(in) :: flip_sign
    logical,optional,intent(in)::transpose_input,source_contract,allow_zero
    type(legacy_random_state), intent(inout) :: rng
    real(dp), allocatable, intent(out) :: s(:),u(:,:),vt(:,:)
    real(dp), allocatable :: a(:,:),q(:,:),b(:,:),left(:,:),right(:,:),values(:),work_u(:,:),work_v(:,:),next(:,:)
    integer :: i,j,iterations,m,p,r,keep,index,extra,min_components
    character(8) :: normalizer
    logical :: orient
    logical :: transposed,public_contract
    public_contract=.false.;if(present(source_contract))public_contract=source_contract
    extra=10;if(present(n_oversamples)) extra=n_oversamples
    call require(extra>=0,'randomized SVD oversampling must be nonnegative')
    ! FactorAnalysis skips nested public parameter validation for zero factors.
    ! Standalone/public callers retain the positive-component contract.
    min_components=1
    if(present(allow_zero))then
      if(allow_zero)min_components=0
    end if
    call require(k>=min_components.and.k<=huge(k)-extra,'invalid randomized SVD component count')
    if(present(n_iter)) call require(n_iter>=0,'randomized SVD iteration count must be nonnegative')
    normalizer='auto';if(present(power_iteration_normalizer)) normalizer=power_iteration_normalizer
    call require(any(normalizer==[character(8)::'auto','none','LU','QR']),'unsupported randomized SVD normalizer')
    if(public_contract.and.present(power_iteration_normalizer))then
      select case(normalizer)
      case('auto','none');call require(len(power_iteration_normalizer)==4,'unsupported randomized SVD normalizer')
      case('LU','QR');call require(len(power_iteration_normalizer)==2,'unsupported randomized SVD normalizer')
      end select
    end if
    orient=.true.;if(present(flip_sign)) orient=flip_sign
    transposed=n_rows<n_cols
    if(present(transpose_input))transposed=transpose_input
    if(present(x)) then
      if(transposed) then
        a=transpose(x)
      else
        a=x
      end if
    end if
    m=n_rows;p=n_cols
    if(transposed)then
      m=n_cols;p=n_rows
    end if
    if(public_contract)then
      call require(int(p,int64)*(k+extra)<=huge(0),'randomized SVD sample exceeds native array range')
      call require(int(m,int64)*min(m,k+extra)<=huge(0),'randomized SVD basis exceeds native array range')
    end if
    allocate(q(p,k+extra))
    do i=1,p
      do j=1,k+extra
        q(i,j)=rng%normal()
      end do
    end do
    iterations=4
    if(k<.1_dp*min(n_rows,n_cols)) iterations=7
    if(present(n_iter)) iterations=n_iter
    if(normalizer=='auto') then
      normalizer='LU';if(iterations<=2) normalizer='none'
    end if
    do i=1,iterations
      if(present(sparse_x)) then
        next=csr_product(sparse_x,q,transposed)
      else
        next=matmul(a,q)
      end if
      select case(normalizer)
      case('none');q=next
      case('LU');q=lu_basis(next)
      case('QR');q=qr_basis(next,source_reflector=public_contract)
      end select
      if(present(sparse_x)) then
        next=csr_product(sparse_x,q,.not.transposed)
      else
        next=matmul(transpose(a),q)
      end if
      select case(normalizer)
      case('none');q=next
      case('LU');q=lu_basis(next)
      case('QR');q=qr_basis(next,source_reflector=public_contract)
      end select
    end do
    if(present(sparse_x)) then
      next=csr_product(sparse_x,q,transposed);q=qr_basis(next,source_reflector=public_contract)
      b=transpose(csr_product(sparse_x,q,.not.transposed))
    else
      q=qr_basis(matmul(a,q),source_reflector=public_contract);b=matmul(transpose(q),a)
    end if
    r=size(b,1)
    if(public_contract.and.min(r,p)==0)then
      call require(.not.orient.or.n_rows>0,'randomized SVD sign selection requires nonempty sample axis')
      allocate(s(0),u(n_rows,0),vt(0,n_cols));return
    end if
    if(public_contract.and.r>p)then
      ! A forced orientation can make B tall. Keep the Jacobi system thin.
      allocate(values(p),work_u(r,p),work_v(p,p))
      call dense_svd(b,values,work_u,work_v)
      call complete_null_columns(work_u)
      left=matmul(q,work_u);right=work_v
    else
      ! SVD of B.T keeps the Jacobi system at the sampled range dimension.
      allocate(values(r),work_u(p,r),work_v(r,r))
      call dense_svd(transpose(b),values,work_u,work_v)
      if(public_contract)call complete_null_columns(work_u)
      left=matmul(q,work_v); right=work_u
    end if
    keep=min(k,r,p)
    do j=1,keep
      if(.not.orient) cycle
      if(transposed) then
        index=maxloc(abs(right(:,j)),dim=1)
        if(right(index,j)>=0) cycle
      else
        index=maxloc(abs(left(:,j)),dim=1)
        if(left(index,j)>=0) cycle
      end if
      left(:,j)=-left(:,j); right(:,j)=-right(:,j)
    end do
    s=values(:keep)
    if(transposed) then
      u=right(:,:keep); vt=transpose(left(:,:keep))
    else
      u=left(:,:keep); vt=transpose(right(:,:keep))
    end if
  end subroutine
  subroutine complete_null_columns(vectors)
    real(dp),intent(inout)::vectors(:,:)
    real(dp),allocatable::column(:)
    real(dp)::norm
    integer::j,i,pass
    ! Jacobi stores zero columns for zero singular values. Public economy SVD
    ! needs orthonormal null completions, which are not uniquely prescribed.
    allocate(column(size(vectors,1)))
    do j=1,size(vectors,2)
      if(any(vectors(:,j)/=0))cycle
      do i=1,size(vectors,1)
        column=0;column(i)=1
        do pass=1,2
          column=column-matmul(vectors(:,:j-1),matmul(transpose(vectors(:,:j-1)),column))
        end do
        norm=sqrt(sum(column*column))
        if(norm<=1.e-8_dp)cycle
        vectors(:,j)=column/norm;exit
      end do
      call require(any(vectors(:,j)/=0),'randomized SVD null completion failed')
    end do
  end subroutine
end module
