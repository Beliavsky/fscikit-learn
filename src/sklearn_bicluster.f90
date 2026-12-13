! Native sklearn 1.6.1 spectral co-/biclustering. BSD provenance in THIRD_PARTY_NOTICES.md.
module sklearn_bicluster
  use sklearn_common, only: dp,require,check_x,dense_svd,argsort
  use sklearn_centroid_core, only: fit_centroids
  use sklearn_kmeans_core,only:k_means,kmeans_result
  use sklearn_minibatch_kmeans, only: mini_batch_kmeans
  use sklearn_randomized_svd_core,only:randomized_svd,qr_basis
  use sklearn_arpack,only:symmetric_arpack
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csr_from_csc,csr_active_prefix
  use sklearn_libsvm_sparse,only:svm_sorted,sparse_rows
  use sklearn_sparse_indexing,only:csr_columns
  use sklearn_ieee_math,only:ieee_product
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_value,ieee_positive_inf
  implicit none
  private
  public :: spectral_coclustering,spectral_biclustering
  type(legacy_random_state),save::default_arpack_rng
  logical,save::default_arpack_initialized=.false.
  type :: bicluster_base
    integer :: n_init=10,random_state=0,n_features_in_=0,n_rows_=0,n_biclusters_=0,n_normalization_iter_=0
    character(16) :: init='k-means++'
    character(16) :: svd_method='full'
    integer :: n_svd_vecs=-1
    logical :: mini_batch=.false.,normalization_converged_=.false.
    logical :: sparse_input_=.false.
    type(csr_matrix)::normalized_sparse_
    integer, allocatable :: row_labels_(:),column_labels_(:)
    logical, allocatable :: rows_(:,:),columns_(:,:)
    real(dp), allocatable :: normalized_data_(:,:),singular_values_(:),left_vectors_(:,:),right_vectors_(:,:)
    real(dp), allocatable :: initial_centers(:,:)
  contains
    procedure :: get_indices
    procedure :: get_shape
    procedure,private :: get_submatrix_dense=>get_submatrix
    procedure,private :: get_submatrix_csr,get_submatrix_csc
    generic :: get_submatrix=>get_submatrix_dense,get_submatrix_csr,get_submatrix_csc
    procedure :: get_biclusters
  end type
  type, extends(bicluster_base) :: spectral_coclustering
    integer :: n_clusters=3,n_iter_=0
    real(dp) :: inertia_=0
    real(dp), allocatable :: row_scaling_(:),column_scaling_(:),embedding_(:,:)
  contains
    procedure,private :: coclustering_fit,coclustering_fit_csr,coclustering_fit_csc
    generic :: fit=>coclustering_fit,coclustering_fit_csr,coclustering_fit_csc
  end type
  type, extends(bicluster_base) :: spectral_biclustering
    integer :: n_clusters=3,n_row_clusters=0,n_column_clusters=0,n_components=6,n_best=3
    character(16) :: method='bistochastic'
    integer, allocatable :: best_left_indices_(:),best_right_indices_(:)
    real(dp), allocatable :: left_piecewise_errors_(:),right_piecewise_errors_(:)
    real(dp), allocatable :: row_projection_(:,:),column_projection_(:,:)
  contains
    procedure,private :: biclustering_fit,biclustering_fit_csr,biclustering_fit_csc
    generic :: fit=>biclustering_fit,biclustering_fit_csr,biclustering_fit_csc
  end type
contains
  subroutine controls(self,x)
    class(bicluster_base), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    call check_x(x)
    self%sparse_input_=.false.
    self%normalized_sparse_=csr_matrix()
    call shape_controls(self,size(x,1),size(x,2))
  end subroutine
  subroutine shape_controls(self,n,p)
    class(bicluster_base),intent(inout)::self
    integer,intent(in)::n,p
    call require(n>0.and.p>0,'spectral bicluster input must be nonempty')
    call require(self%n_init>=1,'spectral bicluster n_init must be positive')
    call require(self%random_state>=0,'spectral bicluster seed must be nonnegative')
    call require(self%init=='random'.or.self%init=='k-means++','unknown spectral bicluster initialization')
    call require(any(self%svd_method==[character(16)::'full','randomized','arpack']),'unsupported spectral bicluster svd_method')
    call require(self%n_svd_vecs>=-1,'spectral bicluster n_svd_vecs must be nonnegative or -1 for None')
    self%n_rows_=n; self%n_features_in_=p
  end subroutine
  function checked_sparse(x,row_tail)result(z)
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z,sorted
    real(dp),intent(out)::row_tail
    integer::i,k,used,first
    logical::canonical
    z=csr_active_prefix(x)
    ! validate_data accepts CSR without conversion and tests its entire buffer.
    ! CSC conversion discards spare capacity before reaching this routine.
    call require(all(ieee_is_finite(x%data)),'spectral bicluster sparse input must be finite')
    canonical=.true.;row_tail=0
    do i=1,z%n_rows
      do k=z%indptr(i)+1,z%indptr(i+1)-1
        if(z%indices(k)<=z%indices(k-1))canonical=.false.
      end do
    end do
    if(canonical.and.z%nnz()<size(x%data))then
      ! Canonical SciPy sum_duplicates returns without pruning capacity. min()
      ! sees the buffer, and row reduceat includes its tail in the last row.
      call require(all(x%data(z%nnz()+1:)>=0),'cannot shift a negative sparse spectral bicluster input')
      row_tail=sum(x%data(z%nnz()+1:))
    end if
    sorted=svm_sorted(z);used=0
    ! SciPy sparse min() sums duplicates before testing nonnegativity.
    do i=1,z%n_rows
      first=used+1
      do k=sorted%indptr(i),sorted%indptr(i+1)-1
        if(used>=first)then
          if(z%indices(used)==sorted%indices(k))then
            z%data(used)=z%data(used)+sorted%data(k);cycle
          end if
        end if
        used=used+1;z%indices(used)=sorted%indices(k);z%data(used)=sorted%data(k)
      end do
      z%indptr(i+1)=used+1
    end do
    z%indices=z%indices(:used);z%data=z%data(:used)
    call require(all(ieee_is_finite(z%data)),'spectral bicluster duplicate sum overflow')
    call require(all(z%data>=0),'cannot shift a negative sparse spectral bicluster input')
  end function
  subroutine sparse_controls(self,x,z,row_tail)
    class(bicluster_base),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix),intent(out)::z
    real(dp),intent(out)::row_tail
    z=checked_sparse(x,row_tail)
    call shape_controls(self,z%n_rows,z%n_cols)
    self%sparse_input_=.true.
    if(allocated(self%normalized_data_))deallocate(self%normalized_data_)
  end subroutine
  subroutine scale_sparse(x,z,rs,cs,row_tail)
    type(csr_matrix),intent(in)::x
    type(csr_matrix),intent(out)::z
    real(dp),allocatable,intent(out)::rs(:),cs(:)
    real(dp),intent(in)::row_tail
    real(dp)::value
    logical::stored
    integer::i,k,used
    allocate(rs(x%n_rows),cs(x%n_cols));rs=0;cs=0
    do i=1,x%n_rows
      do k=x%indptr(i),x%indptr(i+1)-1
        rs(i)=rs(i)+x%data(k);cs(x%indices(k))=cs(x%indices(k))+x%data(k)
      end do
    end do
    do i=x%n_rows,1,-1
      if(x%indptr(i+1)>x%indptr(i))then
        rs(i)=rs(i)+row_tail;exit
      end if
    end do
    call require(all(ieee_is_finite(rs)).and.all(ieee_is_finite(cs)),'spectral bicluster margin overflow')
    do i=1,size(rs)
      if(rs(i)>0)then
        rs(i)=1/sqrt(rs(i))
      else
        rs(i)=ieee_value(0._dp,ieee_positive_inf)
      end if
    end do
    do i=1,size(cs)
      if(cs(i)>0)then
        cs(i)=1/sqrt(cs(i))
      else
        cs(i)=ieee_value(0._dp,ieee_positive_inf)
      end if
    end do
    z=x;used=0
    do i=1,x%n_rows
      do k=x%indptr(i),x%indptr(i+1)-1
        value=ieee_product(ieee_product(rs(i),x%data(k)),cs(x%indices(k)))
        ! Sparse products retain NaN from infinite diagonal times stored zero.
        stored=.not.ieee_is_finite(value)
        if(.not.stored)stored=value/=0
        if(.not.stored)cycle
        used=used+1;z%indices(used)=x%indices(k)
        z%data(used)=value
      end do
      z%indptr(i+1)=used+1
    end do
    z%indices=z%indices(:used);z%data=z%data(:used)
  end subroutine
  function sparse_product(x,right,transposed)result(z)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::right(:,:)
    logical,intent(in)::transposed
    real(dp),allocatable::z(:,:)
    integer::i,j,k
    if(.not.transposed)then
      z=x%matmul(right);return
    end if
    allocate(z(x%n_cols,size(right,2)));z=0
    do j=1,size(right,2)
      do i=1,x%n_rows
        do k=x%indptr(i),x%indptr(i+1)-1
          z(x%indices(k),j)=z(x%indices(k),j)+x%data(k)*right(i,j)
        end do
      end do
    end do
  end function
  function nonnegative(x,minimum) result(z)
    real(dp), intent(in) :: x(:,:),minimum
    real(dp) :: z(size(x,1),size(x,2))
    z=x+max(0._dp,minimum-minval(x))
    call require(all(ieee_is_finite(z)),'spectral bicluster data shift overflow')
  end function
  subroutine scale_normalize(x,z,row_scale,column_scale)
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable, intent(out) :: z(:,:),row_scale(:),column_scale(:)
    real(dp) :: work(size(x,1),size(x,2)),rs(size(x,1)),cs(size(x,2))
    work=nonnegative(x,0._dp); rs=sum(work,dim=2); cs=sum(work,dim=1)
    call require(all(ieee_is_finite(rs)).and.all(ieee_is_finite(cs)),'spectral bicluster margin overflow')
    call require(all(rs>0).and.all(cs>0),'spectral bicluster normalization needs positive row and column sums')
    row_scale=1/sqrt(rs); column_scale=1/sqrt(cs)
    z=spread(row_scale,2,size(x,2))*work*spread(column_scale,1,size(x,1))
  end subroutine
  subroutine normalize(self,x,method)
    class(bicluster_base), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    character(*), intent(in) :: method
    real(dp), allocatable :: old(:,:),updated(:,:),rs(:),cs(:)
    real(dp) :: row_mean(size(x,1)),col_mean(size(x,2)),mean
    integer :: it
    self%normalization_converged_=.true.; self%n_normalization_iter_=1
    select case(method)
    case('scale')
      call scale_normalize(x,self%normalized_data_,rs,cs)
    case('log')
      old=log(nonnegative(x,1._dp)); row_mean=sum(old,dim=2)/size(x,2)
      col_mean=sum(old,dim=1)/size(x,1); mean=sum(row_mean)/size(x,1)
      self%normalized_data_=old-spread(row_mean,2,size(x,2))-spread(col_mean,1,size(x,1))+mean
    case('bistochastic')
      old=nonnegative(x,0._dp); self%normalization_converged_=.false.
      do it=1,1000
        call scale_normalize(old,updated,rs,cs)
        if(sqrt(sum((old-updated)**2))<1.e-5_dp) then
          self%normalization_converged_=.true.; exit
        end if
        old=updated
      end do
      self%n_normalization_iter_=min(it,1000); self%normalized_data_=updated
    end select
  end subroutine
  subroutine complete_left(u)
    real(dp), intent(inout) :: u(:,:)
    real(dp) :: candidate(size(u,1)),best(size(u,1)),length,best_length
    integer :: j,i,k,pass
    do j=1,size(u,2)
      if(sum(u(:,j)**2)>.5_dp) cycle
      best_length=-1
      do i=1,size(u,1)
        candidate=0; candidate(i)=1
        do pass=1,2
          do k=1,size(u,2)
            if(k==j) cycle
            candidate=candidate-u(:,k)*dot_product(u(:,k),candidate)
          end do
        end do
        length=sum(candidate**2)
        if(length>best_length) then
          best_length=length; best=candidate
        end if
        ! At most 2*rank coordinates can have squared residual below one half.
        if(best_length>=.5_dp) exit
      end do
      call require(best_length>epsilon(1._dp)**2,'spectral bicluster null-space completion failed')
      u(:,j)=best/sqrt(best_length)
    end do
  end subroutine
  subroutine factor(self,requested,discard,svd_random_state)
    class(bicluster_base), intent(inout) :: self
    integer(int64), intent(in) :: requested
    integer, intent(in) :: discard
    type(legacy_random_state),optional,intent(inout)::svd_random_state
    real(dp), allocatable :: u(:,:),v(:,:),s(:),tu(:,:),tv(:,:),vt(:,:)
    type(legacy_random_state)::rng
    integer :: m,n,r,keep,j,pivot,extra
    m=self%n_rows_; n=self%n_features_in_; r=min(m,n); keep=int(min(requested,int(r,int64)))
    call require(keep>discard,'spectral bicluster has no singular vectors after discarding the leading vector')
    if(self%svd_method=='arpack')then
      call require(requested<int(r,int64),'spectral bicluster ARPACK requires rank < min(shape)')
      if(present(svd_random_state))then
        call arpack_factor(self,int(requested),discard,svd_random_state)
      else
        if(.not.default_arpack_initialized)then
          call default_arpack_rng%seed(0);default_arpack_initialized=.true.
        end if
        call arpack_factor(self,int(requested),discard,default_arpack_rng)
      end if
      return
    end if
    if(self%svd_method=='randomized')then
      extra=10;if(self%n_svd_vecs>=0)extra=self%n_svd_vecs
      call require(requested<=int(huge(1)-extra,int64),'spectral bicluster SVD sample exceeds native integer capacity')
      call rng%seed(self%random_state)
      if(self%sparse_input_)then
        call randomized_svd(self%normalized_sparse_,int(requested),rng,s,u,vt,n_oversamples=extra,source_contract=.true.)
      else
        call randomized_svd(self%normalized_data_,int(requested),rng,s,u,vt,n_oversamples=extra,source_contract=.true.)
      end if
      keep=size(s)
      self%singular_values_=s
      self%left_vectors_=u(:,discard+1:keep);self%right_vectors_=transpose(vt(discard+1:keep,:))
      return
    end if
    ! Native full is an explicitly dense compatibility backend.
    if(self%sparse_input_)self%normalized_data_=self%normalized_sparse_%to_dense()
    allocate(s(r))
    if(m>=n) then
      allocate(u(m,r),v(n,r)); call dense_svd(self%normalized_data_,s,u,v); call complete_left(u(:,:keep))
    else
      allocate(tu(n,r),tv(m,r)); call dense_svd(transpose(self%normalized_data_),s,tu,tv)
      call complete_left(tu(:,:keep)); u=tv; v=tu
    end if
    do j=1,r
      pivot=maxloc(abs(v(:,j)),dim=1)
      if(v(pivot,j)<0) then
        v(:,j)=-v(:,j); u(:,j)=-u(:,j)
      end if
    end do
    self%singular_values_=s(:keep)
    self%left_vectors_=u(:,discard+1:keep); self%right_vectors_=v(:,discard+1:keep)
    if(self%sparse_input_)deallocate(self%normalized_data_)
  end subroutine
  subroutine arpack_factor(self,k,discard,rng)
    class(bicluster_base),intent(inout)::self
    integer,intent(in)::k,discard
    type(legacy_random_state),intent(inout)::rng
    real(dp),allocatable::initial(:),values(:),basis(:,:),av(:,:),u(:,:),small_v(:,:),s(:),left(:,:),right(:,:),scratch(:)
    integer::m,n,q,i,pivot,info
    character(96)::message
    m=self%n_rows_;n=self%n_features_in_;q=min(m,n)
    if(self%n_svd_vecs>=0)call require(self%n_svd_vecs>k.and.self%n_svd_vecs<q, &
      'spectral bicluster ARPACK requires rank < n_svd_vecs < min(shape)')
    call require(int(max(m,n),int64)*k<=huge(1),'spectral bicluster ARPACK workspace exceeds native index range')
    allocate(initial(q),scratch(max(m,n)))
    do i=1,q
      initial(i)=rng%normal()
    end do
    if(self%n_svd_vecs<0)then
      call symmetric_arpack(q,k,normal_operator,initial,values,basis,0._dp,info)
    else
      call symmetric_arpack(q,k,normal_operator,initial,values,basis,0._dp,info,ncv=self%n_svd_vecs)
    end if
    write(message,'(a,i0)')'spectral bicluster ARPACK failed with info=',info
    call require(info==0,trim(message))
    basis=qr_basis(basis,source_reflector=.true.)
    allocate(av(max(m,n),k),u(max(m,n),k),small_v(k,k),s(k))
    if(self%sparse_input_)then
      av=sparse_product(self%normalized_sparse_,basis,m<n)
    else if(m>=n)then
      av=matmul(self%normalized_data_,basis)
    else
      av=matmul(transpose(self%normalized_data_),basis)
    end if
    call dense_svd(av,s,u,small_v);call complete_left(u)
    if(m>=n)then
      left=u;right=matmul(basis,small_v)
    else
      left=matmul(basis,small_v);right=u
    end if
    ! scipy svds returns selected triplets in ascending order; Source discards
    ! from that order. Keep that behavior even though randomized uses descending.
    left=left(:,k:1:-1);right=right(:,k:1:-1);s=s(k:1:-1)
    do i=1,k
      pivot=maxloc(abs(right(:,i)),dim=1)
      if(right(pivot,i)<0)then
        right(:,i)=-right(:,i);left(:,i)=-left(:,i)
      end if
    end do
    self%singular_values_=s
    self%left_vectors_=left(:,discard+1:);self%right_vectors_=right(:,discard+1:)
  contains
    subroutine normal_operator(input,output)
      real(dp),intent(in)::input(:)
      real(dp),intent(out)::output(:)
      real(dp),allocatable::first(:,:),second(:,:)
      if(self%sparse_input_)then
        first=sparse_product(self%normalized_sparse_,reshape(input,[q,1]),m<n)
        second=sparse_product(self%normalized_sparse_,first,m>=n)
        output=second(:,1)
      else if(m>=n)then
        scratch(:m)=matmul(self%normalized_data_,input)
        output=matmul(transpose(self%normalized_data_),scratch(:m))
      else
        scratch(:n)=matmul(transpose(self%normalized_data_),input)
        output=matmul(self%normalized_data_,scratch(:n))
      end if
    end subroutine
  end subroutine

  subroutine cluster(self,data,k,centers,labels,cost,n_iter)
    class(bicluster_base), intent(in) :: self
    real(dp), intent(in) :: data(:,:)
    integer, intent(in) :: k
    real(dp), allocatable, intent(out) :: centers(:,:)
    integer, allocatable, intent(out) :: labels(:)
    real(dp), intent(out) :: cost
    integer, intent(out) :: n_iter
    type(mini_batch_kmeans) :: model
    type(kmeans_result)::result
    call check_x(data); call require(k>0.and.k<=size(data,1),'spectral bicluster centroid count exceeds observations')
    if(self%mini_batch) then
      model%n_clusters=k; model%n_init=self%n_init; model%init=self%init; model%random_state=self%random_state
      if(allocated(self%initial_centers))model%initial_centers=self%initial_centers
      call model%fit(data); centers=model%cluster_centers_; labels=model%labels_
      cost=model%inertia_; n_iter=model%n_iter_
    else if(allocated(self%initial_centers))then
      result=k_means(data,k,n_init=self%n_init,random_state=self%random_state,init_centers=self%initial_centers)
      centers=result%centers;labels=result%labels;cost=result%inertia;n_iter=result%n_iter
    else
      call fit_centroids(data,k,self%n_init,self%random_state,self%init,centers,labels,cost,n_iter)
    end if
  end subroutine
  subroutine coclustering_fit(self,x,svd_random_state)
    class(spectral_coclustering), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::svd_random_state
    integer :: n
    call controls(self,x); n=size(x,1)
    call require(self%n_clusters>=2.and.self%n_clusters<=n,'invalid SpectralCoclustering n_clusters (need 2 to n_rows)')
    call scale_normalize(x,self%normalized_data_,self%row_scaling_,self%column_scaling_)
    call coclustering_finish(self,svd_random_state)
  end subroutine
  subroutine coclustering_fit_csr(self,x,svd_random_state)
    class(spectral_coclustering),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::svd_random_state
    type(csr_matrix)::z
    real(dp)::row_tail
    call sparse_controls(self,x,z,row_tail)
    call require(self%n_clusters>=2.and.self%n_clusters<=self%n_rows_,'invalid SpectralCoclustering n_clusters (need 2 to n_rows)')
    call scale_sparse(z,self%normalized_sparse_,self%row_scaling_,self%column_scaling_,row_tail)
    call coclustering_finish(self,svd_random_state)
  end subroutine
  subroutine coclustering_fit_csc(self,x,svd_random_state)
    class(spectral_coclustering),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::svd_random_state
    call coclustering_fit_csr(self,csr_from_csc(x),svd_random_state)
  end subroutine
  subroutine coclustering_finish(self,svd_random_state)
    class(spectral_coclustering),intent(inout)::self
    type(legacy_random_state),optional,intent(inout)::svd_random_state
    real(dp),allocatable::centers(:,:)
    integer,allocatable::labels(:)
    integer::requested,j,n,p,i
    integer(int64)::power
    n=self%n_rows_;p=self%n_features_in_
    self%n_normalization_iter_=1; self%normalization_converged_=.true.
    power=1; requested=1
    do while(power<self%n_clusters)
      power=2*power; requested=requested+1
    end do
    call factor(self,int(requested,int64),1,svd_random_state)
    self%embedding_=spread(spread(0._dp,1,n+p),2,size(self%left_vectors_,2))
    do j=1,size(self%left_vectors_,2)
      if(self%sparse_input_)then
        do i=1,n
          self%embedding_(i,j)=ieee_product(self%row_scaling_(i),self%left_vectors_(i,j))
        end do
        do i=1,p
          self%embedding_(n+i,j)=ieee_product(self%column_scaling_(i),self%right_vectors_(i,j))
        end do
      else
        self%embedding_(:n,j)=self%row_scaling_*self%left_vectors_(:,j)
        self%embedding_(n+1:,j)=self%column_scaling_*self%right_vectors_(:,j)
      end if
    end do
    call cluster(self,self%embedding_,self%n_clusters,centers,labels,self%inertia_,self%n_iter_)
    self%row_labels_=labels(:n); self%column_labels_=labels(n+1:); self%n_biclusters_=self%n_clusters
    self%rows_=spread(spread(.false.,1,self%n_clusters),2,n)
    do j=1,self%n_clusters
      self%rows_(j,:)=self%row_labels_==j-1
    end do
    self%columns_=spread(spread(.false.,1,self%n_clusters),2,p)
    do j=1,self%n_clusters
      self%columns_(j,:)=self%column_labels_==j-1
    end do
  end subroutine
  subroutine best_piecewise(self,vectors,k,errors,indices)
    class(bicluster_base), intent(in) :: self
    real(dp), intent(in) :: vectors(:,:)
    integer, intent(in) :: k
    real(dp), allocatable, intent(out) :: errors(:)
    integer, allocatable, intent(out) :: indices(:)
    real(dp), allocatable :: centers(:,:)
    integer, allocatable :: labels(:)
    real(dp) :: cost
    integer :: i,it
    allocate(errors(size(vectors,2)))
    do i=1,size(vectors,2)
      call cluster(self,vectors(:,i:i),k,centers,labels,cost,it)
      errors(i)=sqrt(sum((vectors(:,i)-centers(labels+1,1))**2))
    end do
    indices=argsort(errors)-1
  end subroutine
  subroutine biclustering_fit(self,x,svd_random_state)
    class(spectral_biclustering), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::svd_random_state
    integer :: kr,kc
    call controls(self,x)
    call biclustering_parameters(self,kr,kc)
    call normalize(self,x,self%method)
    call biclustering_finish(self,kr,kc,svd_random_state,x=x)
  end subroutine
  subroutine biclustering_parameters(self,kr,kc)
    class(spectral_biclustering),intent(in)::self
    integer,intent(out)::kr,kc
    kr=self%n_clusters; kc=self%n_clusters
    if(self%n_row_clusters/=0.or.self%n_column_clusters/=0) then
      call require(self%n_row_clusters>0.and.self%n_column_clusters>0,'spectral bicluster cluster overrides need a pair')
      kr=self%n_row_clusters; kc=self%n_column_clusters
    end if
    call require(kr>=1.and.kr<=self%n_rows_,'invalid SpectralBiclustering row clusters')
    call require(kc>=1.and.kc<=min(self%n_rows_,self%n_features_in_),'invalid SpectralBiclustering column clusters')
    call require(self%n_components>=1.and.self%n_best>=1,'spectral bicluster component counts must be positive')
    call require(self%n_best<=self%n_components,'spectral bicluster n_best exceeds n_components')
    call require(self%method=='scale'.or.self%method=='bistochastic'.or.self%method=='log', &
      'unknown spectral bicluster normalization')
  end subroutine
  subroutine biclustering_fit_csr(self,x,svd_random_state)
    class(spectral_biclustering),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::svd_random_state
    type(csr_matrix)::z
    real(dp),allocatable::rs(:),cs(:)
    real(dp)::row_tail
    integer::kr,kc
    call sparse_controls(self,x,z,row_tail);call biclustering_parameters(self,kr,kc)
    call require(self%method/='log','cannot compute log normalization of a sparse matrix')
    ! sklearn 1.6.1 sparse bistochastic compares X_scaled.data with X.data
    ! before assigning X_new. The first distance is zero, so exactly one pass.
    call scale_sparse(z,self%normalized_sparse_,rs,cs,row_tail)
    self%n_normalization_iter_=1;self%normalization_converged_=.true.
    call biclustering_finish(self,kr,kc,svd_random_state,sparse_x=z)
  end subroutine
  subroutine biclustering_fit_csc(self,x,svd_random_state)
    class(spectral_biclustering),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::svd_random_state
    call biclustering_fit_csr(self,csr_from_csc(x),svd_random_state)
  end subroutine
  subroutine biclustering_finish(self,kr,kc,svd_random_state,x,sparse_x)
    class(spectral_biclustering),intent(inout)::self
    integer,intent(in)::kr,kc
    type(legacy_random_state),optional,intent(inout)::svd_random_state
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix),optional,intent(in)::sparse_x
    real(dp),allocatable::centers(:,:)
    real(dp)::cost
    integer::discard,best,i,j,index,it
    discard=1
    if(self%method=='log') discard=0
    call factor(self,int(self%n_components,int64)+discard,discard,svd_random_state)
    call best_piecewise(self,self%left_vectors_,kr,self%left_piecewise_errors_,self%best_left_indices_)
    call best_piecewise(self,self%right_vectors_,kc,self%right_piecewise_errors_,self%best_right_indices_)
    best=min(self%n_best,size(self%left_vectors_,2))
    self%best_left_indices_=self%best_left_indices_(:best); self%best_right_indices_=self%best_right_indices_(:best)
    if(present(sparse_x))then
      self%row_projection_=sparse_product(sparse_x,self%right_vectors_(:,self%best_right_indices_+1),.false.)
      self%column_projection_=sparse_product(sparse_x,self%left_vectors_(:,self%best_left_indices_+1),.true.)
    else
      self%row_projection_=matmul(x,self%right_vectors_(:,self%best_right_indices_+1))
      self%column_projection_=matmul(transpose(x),self%left_vectors_(:,self%best_left_indices_+1))
    end if
    call cluster(self,self%row_projection_,kr,centers,self%row_labels_,cost,it)
    call cluster(self,self%column_projection_,kc,centers,self%column_labels_,cost,it)
    call require(int(kr,int64)*kc<=huge(1),'spectral bicluster indicator count overflow')
    self%n_biclusters_=kr*kc
    self%rows_=spread(spread(.false.,1,kr*kc),2,self%n_rows_)
    self%columns_=spread(spread(.false.,1,kr*kc),2,self%n_features_in_)
    do i=1,kr
      do j=1,kc
        index=(i-1)*kc+j
        self%rows_(index,:)=self%row_labels_==i-1; self%columns_(index,:)=self%column_labels_==j-1
      end do
    end do
  end subroutine
  subroutine checked_index(self,index,position)
    class(bicluster_base), intent(in) :: self
    integer, intent(in) :: index
    integer, intent(out) :: position
    call require(allocated(self%rows_),'spectral bicluster is not fitted')
    call require(index>=0.and.index<self%n_biclusters_,'spectral bicluster index out of range')
    position=index+1
  end subroutine
  subroutine get_indices(self,index,row_indices,column_indices)
    class(bicluster_base), intent(in) :: self
    integer, intent(in) :: index
    integer, allocatable, intent(out) :: row_indices(:),column_indices(:)
    integer :: position,i
    call checked_index(self,index,position)
    row_indices=pack([(i,i=1,self%n_rows_)],self%rows_(position,:))
    column_indices=pack([(i,i=1,self%n_features_in_)],self%columns_(position,:))
  end subroutine
  function get_shape(self,index) result(dimensions)
    class(bicluster_base), intent(in) :: self
    integer, intent(in) :: index
    integer :: dimensions(2),position
    call checked_index(self,index,position)
    dimensions=[count(self%rows_(position,:)),count(self%columns_(position,:))]
  end function
  function get_submatrix(self,index,data) result(values)
    class(bicluster_base), intent(in) :: self
    integer, intent(in) :: index
    real(dp), intent(in) :: data(:,:)
    real(dp), allocatable :: values(:,:)
    integer, allocatable :: rows(:),columns(:)
    call self%get_indices(index,rows,columns); call check_x(data)
    call require(all(shape(data)==[self%n_rows_,self%n_features_in_]),'spectral bicluster submatrix data shape mismatch')
    values=data(rows,columns)
  end function
  function get_submatrix_csr(self,index,data)result(values)
    class(bicluster_base),intent(in)::self
    integer,intent(in)::index
    type(csr_matrix),intent(in)::data
    type(csr_matrix)::values,z
    integer,allocatable::rows(:),columns(:)
    call self%get_indices(index,rows,columns)
    z=csr_active_prefix(data)
    call require(all(ieee_is_finite(data%data)),'spectral bicluster submatrix sparse data must be finite')
    call require(z%n_rows==self%n_rows_.and.z%n_cols==self%n_features_in_,'spectral bicluster submatrix data shape mismatch')
    values=csr_columns(sparse_rows(z,rows),columns,'spectral bicluster')
  end function
  function get_submatrix_csc(self,index,data)result(values)
    class(bicluster_base),intent(in)::self
    integer,intent(in)::index
    type(csc_matrix),intent(in)::data
    type(csr_matrix)::values
    values=get_submatrix_csr(self,index,csr_from_csc(data))
  end function
  subroutine get_biclusters(self,rows,columns)
    class(bicluster_base), intent(in) :: self
    logical, allocatable, intent(out) :: rows(:,:),columns(:,:)
    call require(allocated(self%rows_),'spectral bicluster is not fitted')
    rows=self%rows_; columns=self%columns_
  end subroutine
end module
