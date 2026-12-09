! Dense/CSR sklearn 1.6.1 MiniBatchKMeans; upstream BSD provenance in THIRD_PARTY_NOTICES.md.
module sklearn_minibatch_kmeans
  use sklearn_sparse,only:csr_matrix
  use sklearn_kmeans_core,only:kmeans_labels,kmeans_distances,kmeans_inertia
  use sklearn_kmeans_core,only:kmeans_initializer,kmeans_csr_initializer
  use sklearn_kmeans_seeding,only:kmeans_plusplus_state
  use sklearn_standard_scaling,only:standard_scaler
  use sklearn_boosting_loss,only:boosting_sum
  use sklearn_numpy_ordering,only:numpy_argsort
  use sklearn_common, only: dp,require,check_x
  use, intrinsic :: iso_fortran_env, only: int64
  use sklearn_legacy_rng, only: legacy_random_state
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: mini_batch_kmeans
  type :: mini_batch_kmeans
    integer :: n_clusters=8,max_iter=100,batch_size=1024,n_init=0,init_size=0,random_state=0
    integer :: max_no_improvement=10,n_iter_=0,n_features_in_=0
    integer(int64) :: n_steps_=0
    character(16) :: init='k-means++'
    real(dp) :: tol=0,reassignment_ratio=.01_dp,inertia_=0
    logical :: compute_labels=.true.,converged_=.false.,has_inertia_=.false.
    real(dp), allocatable :: initial_centers(:,:),cluster_centers_(:,:),counts_(:)
    integer, allocatable :: labels_(:)
    procedure(kmeans_initializer),pointer,nopass::init_callback=>null()
    procedure(kmeans_csr_initializer),pointer,nopass::init_csr_callback=>null()
    type(legacy_random_state), private :: rng
    logical, private :: rng_ready=.false.
    integer, private :: effective_batch=0,effective_init=0,effective_n_init=0
    integer(int64), private :: since_reassign=0
    real(dp), private :: scaled_tol=0
  contains
    procedure,private::fit_dense=>fit,fit_sparse
    generic::fit=>fit_dense,fit_sparse
    procedure,private::partial_fit_dense=>partial_fit,partial_fit_sparse
    generic::partial_fit=>partial_fit_dense,partial_fit_sparse
    procedure,private::predict_dense=>predict,predict_sparse
    generic::predict=>predict_dense,predict_sparse
    procedure,private::transform_dense=>transform,transform_sparse
    generic::transform=>transform_dense,transform_sparse
    procedure,private::score_dense=>score,score_sparse
    generic::score=>score_dense,score_sparse
    procedure,private::fit_predict_dense=>fit_predict,fit_predict_sparse
    generic::fit_predict=>fit_predict_dense,fit_predict_sparse
    procedure,private::fit_transform_dense=>fit_transform,fit_transform_sparse
    generic::fit_transform=>fit_transform_dense,fit_transform_sparse
  end type
contains
  function weights_for(n,sample_weight) result(w)
    integer, intent(in) :: n
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp) :: w(n)
    w=1
    if(present(sample_weight)) then
      call require(size(sample_weight)==n,'MiniBatchKMeans sample weight shape mismatch')
      call require(all(ieee_is_finite(sample_weight)),'MiniBatchKMeans weights must be finite and nonnegative')
      call require(all(sample_weight>=0),'MiniBatchKMeans weights must be finite and nonnegative')
      w=sample_weight
    end if
    call require(ieee_is_finite(sum(w)),'MiniBatchKMeans total sample weight overflow')
  end function
  subroutine parameters(self,x)
    class(mini_batch_kmeans), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: mean(size(x,2))
    integer :: n
    integer(int64) :: initial_size
    call check_x(x); n=size(x,1)
    call require(self%n_clusters>=1.and.self%n_clusters<=n,'invalid MiniBatchKMeans n_clusters')
    call require(self%max_iter>0.and.self%batch_size>0,'invalid MiniBatchKMeans iteration or batch size')
    call require(self%n_init>=0.and.self%init_size>=0,'invalid MiniBatchKMeans initialization controls')
    call require(self%max_no_improvement>=-1,'invalid MiniBatchKMeans no-improvement limit')
    call require(self%random_state>=0,'MiniBatchKMeans seed must be nonnegative')
    call require(ieee_is_finite(self%tol),'MiniBatchKMeans tolerance must be finite and nonnegative')
    call require(self%tol>=0,'MiniBatchKMeans tolerance must be finite and nonnegative')
    call require(ieee_is_finite(self%reassignment_ratio),'MiniBatchKMeans reassignment ratio must be finite and nonnegative')
    call require(self%reassignment_ratio>=0,'MiniBatchKMeans reassignment ratio must be finite and nonnegative')
    call require(self%init=='random'.or.self%init=='k-means++'.or.self%init=='callable','unknown MiniBatchKMeans initialization')
    if(self%init=='callable')then
      call require(associated(self%init_callback),'MiniBatchKMeans initializer callback is not associated for this storage')
      call require(.not.allocated(self%initial_centers),'MiniBatchKMeans callback and fixed centers are mutually exclusive')
    end if
    self%effective_n_init=self%n_init
    if(self%n_init==0) then
      self%effective_n_init=1
      if(self%init=='random'.or.self%init=='callable') self%effective_n_init=3
    end if
    if(allocated(self%initial_centers)) then
      call require(all(shape(self%initial_centers)==[self%n_clusters,size(x,2)]), &
        'MiniBatchKMeans initial center shape mismatch')
      call require(all(ieee_is_finite(self%initial_centers)),'MiniBatchKMeans initial centers must be finite')
      self%effective_n_init=1
    end if
    self%effective_batch=min(self%batch_size,n); initial_size=self%init_size
    if(self%init_size==0) then
      initial_size=3_int64*self%effective_batch
      if(initial_size<self%n_clusters) initial_size=3_int64*self%n_clusters
    else if(self%init_size<self%n_clusters) then
      initial_size=3_int64*self%n_clusters
    end if
    self%effective_init=int(min(initial_size,int(n,int64)))
    self%scaled_tol=0
    if(self%tol>0) then
      mean=sum(x,dim=1)/n
      self%scaled_tol=self%tol*sum(sum((x-spread(mean,1,n))**2,dim=1)/n)/size(x,2)
    end if
    self%n_features_in_=size(x,2)
  end subroutine
  function draw_indices(rng,n,k) result(ids)
    type(legacy_random_state), intent(inout) :: rng
    integer, intent(in) :: n,k
    integer :: ids(k),i
    do i=1,k
      ids(i)=rng%integer_index(n)
    end do
  end function
  function permutation(rng,n) result(ids)
    type(legacy_random_state), intent(inout) :: rng
    integer, intent(in) :: n
    integer :: ids(n),i,j,t
    ids=[(i,i=1,n)]
    do i=n,2,-1
      j=rng%integer_index(i); t=ids(i); ids(i)=ids(j); ids(j)=t
    end do
  end function
  function weighted_draw(rng,w,k) result(ids)
    type(legacy_random_state), intent(inout) :: rng
    real(dp), intent(in) :: w(:)
    integer, intent(in) :: k
    integer :: ids(k),batch(k),found,i,j,needed,index
    real(dp) :: remaining(size(w)),cdf(size(w)),u
    call require(count(w>0)>=k,'MiniBatchKMeans random init needs n_clusters positive-weight rows in subset')
    remaining=w/sum(w); found=0
    do while(found<k)
      if(found>0) remaining(ids(:found))=0
      cdf=remaining
      do i=2,size(w)
        cdf(i)=cdf(i-1)+cdf(i)
      end do
      cdf=cdf/cdf(size(w)); needed=k-found
      do j=1,needed
        u=rng%uniform(); index=size(w)
        do i=1,size(w)
          if(u<cdf(i)) then
            index=i; exit
          end if
        end do
        batch(j)=index
      end do
      ! np.unique(...,return_index=True), reordered by first occurrence.
      do j=1,needed
        if(any(batch(:j-1)==batch(j))) cycle
        found=found+1; ids(found)=batch(j)
      end do
    end do
  end function
  function initialize(self,x,w,rng) result(centers)
    class(mini_batch_kmeans), intent(in) :: self
    real(dp), intent(in) :: x(:,:),w(:)
    type(legacy_random_state), intent(inout) :: rng
    real(dp) :: centers(self%n_clusters,size(x,2))
    real(dp), allocatable :: z(:,:),v(:),seeded(:,:)
    integer, allocatable :: subset(:),ids(:)
    integer :: n,k
    n=size(w); k=self%n_clusters
    if(self%effective_init<n) then
      subset=draw_indices(rng,n,self%effective_init); z=x(subset,:); v=w(subset)
    else
      z=x; v=w
    end if
    ! Source subsampling consumes RNG even when explicit centers were supplied.
    if(allocated(self%initial_centers)) then
      centers=self%initial_centers; return
    end if
    if(self%init=='callable')then
      seeded=self%init_callback(z,self%n_clusters,rng)
      call check_x(seeded)
      call require(all(shape(seeded)==[self%n_clusters,size(x,2)]),'MiniBatchKMeans callback center shape mismatch')
      centers=seeded;return
    end if
    call require(sum(v)>0,'MiniBatchKMeans initialization subset needs positive total weight')
    if(self%init=='random') then
      ids=weighted_draw(rng,v,k); centers=z(ids,:); return
    end if
    call kmeans_plusplus_state(z,k,rng,seeded,v);centers=seeded
  end function
  function assignments(x,centers)result(labels)
    real(dp),intent(in)::x(:,:),centers(:,:)
    integer::labels(size(x,1))
    labels=kmeans_labels(x,centers)+1
  end function
  real(dp)function inertia(x,w,centers)result(value)
    real(dp),intent(in)::x(:,:),w(:),centers(:,:)
    value=kmeans_inertia(x,centers,w)
  end function
  subroutine update(self,x,w,rng,batch_inertia,shift)
    class(mini_batch_kmeans), intent(inout) :: self
    real(dp), intent(in) :: x(:,:),w(:)
    type(legacy_random_state), intent(inout) :: rng
    real(dp), intent(out) :: batch_inertia,shift
    real(dp) :: old(size(self%cluster_centers_,1),size(x,2)),mass,min_count
    logical :: reassign(self%n_clusters),try_reassign
    integer :: labels(size(w)),order(self%n_clusters),i,j,k,t,number
    integer, allocatable :: pool(:)
    old=self%cluster_centers_; labels=assignments(x,old); batch_inertia=0
    self%since_reassign=self%since_reassign+self%effective_batch
    try_reassign=any(self%counts_==0).or.self%since_reassign>=10_int64*self%n_clusters
    if(try_reassign) self%since_reassign=0
    batch_inertia=kmeans_inertia(x,old,w)
    do j=1,self%n_clusters
      mass=sum(w,mask=labels==j)
      if(mass<=0) cycle
      self%cluster_centers_(j,:)=old(j,:)*self%counts_(j)
      do i=1,size(w)
        if(labels(i)==j) self%cluster_centers_(j,:)=self%cluster_centers_(j,:)+w(i)*x(i,:)
      end do
      self%counts_(j)=self%counts_(j)+mass
      self%cluster_centers_(j,:)=self%cluster_centers_(j,:)*(1/self%counts_(j))
    end do
    if(try_reassign.and.self%reassignment_ratio>0) then
      reassign=self%counts_<self%reassignment_ratio*maxval(self%counts_)
      if(count(reassign)>size(w)/2) then
        order=numpy_argsort(self%counts_)
        reassign(order(size(w)/2+1:))=.false.
      end if
      number=count(reassign)
      if(number>0) then
        call require(number<self%n_clusters,'MiniBatchKMeans reassignment would reset every cluster')
        pool=permutation(rng,size(w)); k=0; min_count=minval(self%counts_,mask=.not.reassign)
        do j=1,self%n_clusters
          if(.not.reassign(j)) cycle
          k=k+1; self%cluster_centers_(j,:)=x(pool(k),:); self%counts_(j)=min_count
        end do
      end if
    end if
    shift=sum((old-self%cluster_centers_)**2)
  end subroutine
  subroutine fit(self,x,sample_weight,random_state_stream)
    class(mini_batch_kmeans), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    type(legacy_random_state) :: rng
    real(dp) :: w(size(x,1)),best,value,batch_inertia,shift,ewa,minimum,alpha
    real(dp), allocatable :: centers(:,:)
    integer, allocatable :: ids(:),valid(:)
    integer :: n,trial,no_improvement
    integer(int64) :: step,steps
    logical :: have_minimum,have_ewa
    call parameters(self,x); n=size(x,1); w=weights_for(n,sample_weight)
    call rng%seed(self%random_state)
    if(present(random_state_stream))rng=random_state_stream
    valid=draw_indices(rng,n,self%effective_init);best=huge(1._dp)
    do trial=1,self%effective_n_init
      centers=initialize(self,x,w,rng); value=inertia(x(valid,:),w(valid),centers)
      if(trial==1.or.value<best) then
        best=value; self%cluster_centers_=centers
      end if
    end do
    self%counts_=spread(0._dp,1,self%n_clusters); self%since_reassign=0
    steps=int(self%max_iter,int64)*n/self%effective_batch; have_ewa=.false.; have_minimum=.false.
    no_improvement=0; ewa=0; minimum=0; self%converged_=.false.
    do step=1,steps
      ids=draw_indices(rng,n,self%effective_batch)
      call update(self,x(ids,:),w(ids),rng,batch_inertia,shift)
      if(step==1) cycle
      batch_inertia=batch_inertia/self%effective_batch
      if(.not.have_ewa) then
        ewa=batch_inertia; have_ewa=.true.
      else
        alpha=min(1._dp,2._dp*self%effective_batch/(n+1))
        ewa=ewa*(1-alpha)+batch_inertia*alpha
      end if
      if(self%scaled_tol>0.and.shift<=self%scaled_tol) then
        self%converged_=.true.; exit
      end if
      if(.not.have_minimum.or.ewa<minimum) then
        minimum=ewa; have_minimum=.true.; no_improvement=0
      else
        no_improvement=no_improvement+1
      end if
      if(self%max_no_improvement>=0.and.no_improvement>=self%max_no_improvement) then
        self%converged_=.true.; exit
      end if
    end do
    self%n_steps_=min(step,steps); self%n_iter_=int((self%n_steps_*self%effective_batch+n-1)/n)
    self%has_inertia_=self%compute_labels.or.have_ewa
    if(self%compute_labels) then
      self%labels_=assignments(x,self%cluster_centers_)-1; self%inertia_=inertia(x,w,self%cluster_centers_)
    else
      if(allocated(self%labels_)) deallocate(self%labels_)
      self%inertia_=ewa*n
    end if
    if(present(random_state_stream))random_state_stream=rng
  end subroutine
  subroutine partial_fit(self,x,sample_weight,random_state_stream)
    class(mini_batch_kmeans), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    real(dp) :: w(size(x,1)),value,shift
    ! Use a local RNG copy to avoid aliasing self and its RNG component in update.
    type(legacy_random_state) :: rng
    call check_x(x); w=weights_for(size(x,1),sample_weight)
    if(.not.allocated(self%cluster_centers_)) call parameters(self,x)
    if(present(random_state_stream))then
      rng=random_state_stream
    else
      if(.not.self%rng_ready)then
        call self%rng%seed(self%random_state);self%rng_ready=.true.
      end if
      rng=self%rng
    end if
    if(.not.allocated(self%cluster_centers_)) then
      self%cluster_centers_=initialize(self,x,w,rng)
      self%counts_=spread(0._dp,1,self%n_clusters); self%since_reassign=0; self%n_steps_=0
    else
      call require(size(x,2)==self%n_features_in_,'MiniBatchKMeans query feature count mismatch')
      call require(size(self%cluster_centers_,1)==self%n_clusters,'MiniBatchKMeans n_clusters changed after fitting')
    end if
    call update(self,x,w,rng,value,shift); self%rng=rng
    if(self%compute_labels) then
      self%labels_=assignments(x,self%cluster_centers_)-1; self%inertia_=inertia(x,w,self%cluster_centers_)
      self%has_inertia_=.true.
    end if
    self%n_steps_=self%n_steps_+1
    self%rng_ready=.true.
    if(present(random_state_stream))random_state_stream=rng
  end subroutine
  subroutine query_check(self,x)
    class(mini_batch_kmeans), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    call require(allocated(self%cluster_centers_),'MiniBatchKMeans is not fitted'); call check_x(x)
    call require(size(x,2)==self%n_features_in_,'MiniBatchKMeans query feature count mismatch')
  end subroutine
  function predict(self,x) result(labels)
    class(mini_batch_kmeans), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: labels(size(x,1))
    call query_check(self,x); labels=assignments(x,self%cluster_centers_)-1
  end function
  function transform(self,x)result(values)
    class(mini_batch_kmeans),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    call query_check(self,x);values=kmeans_distances(x,self%cluster_centers_)
  end function
  real(dp) function score(self,x,sample_weight) result(value)
    class(mini_batch_kmeans), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    call query_check(self,x); value=-inertia(x,weights_for(size(x,1),sample_weight),self%cluster_centers_)
  end function
  function fit_predict(self,x,sample_weight,random_state_stream) result(labels)
    class(mini_batch_kmeans), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    integer :: labels(size(x,1))
    call require(self%compute_labels,'MiniBatchKMeans fit_predict requires compute_labels')
    call self%fit(x,sample_weight,random_state_stream); labels=self%labels_
  end function
  function fit_transform(self,x,sample_weight,random_state_stream) result(values)
    class(mini_batch_kmeans), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    real(dp), allocatable :: values(:,:)
    call self%fit(x,sample_weight,random_state_stream); values=self%transform(x)
  end function

  subroutine sparse_check(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'MiniBatchKMeans CSR data must be nonempty')
    call require(all(ieee_is_finite(x%data)),'MiniBatchKMeans CSR data must be finite')
  end subroutine
  function sparse_weights(n,sample_weight)result(w)
    integer,intent(in)::n
    real(dp),optional,intent(in)::sample_weight(:)
    real(dp)::w(n)
    w=1
    if(present(sample_weight))then
      call require(size(sample_weight)==n,'MiniBatchKMeans sample weight shape mismatch')
      call require(all(ieee_is_finite(sample_weight)),'MiniBatchKMeans weights must be finite')
      w=sample_weight
    end if
    call require(ieee_is_finite(boosting_sum(w)),'MiniBatchKMeans total sample weight overflow')
  end function
  function csr_rows(x,rows)result(z)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::rows(:)
    type(csr_matrix)::z
    integer::i,lo,hi,used,nz
    nz=0
    do i=1,size(rows);nz=nz+x%indptr(rows(i)+1)-x%indptr(rows(i));end do
    z%n_rows=size(rows);z%n_cols=x%n_cols
    allocate(z%indptr(size(rows)+1),z%indices(nz),z%data(nz));used=0;z%indptr(1)=1
    do i=1,size(rows)
      lo=x%indptr(rows(i));hi=x%indptr(rows(i)+1)-1;nz=hi-lo+1
      z%indices(used+1:used+nz)=x%indices(lo:hi);z%data(used+1:used+nz)=x%data(lo:hi)
      used=used+nz;z%indptr(i+1)=used+1
    end do
  end function
  function csr_row(x,row,sum_duplicates)result(values)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::row
    logical,intent(in)::sum_duplicates
    real(dp)::values(x%n_cols)
    integer::e,c
    values=0
    do e=x%indptr(row),x%indptr(row+1)-1
      c=x%indices(e)
      if(sum_duplicates)then
        values(c)=values(c)+x%data(e)
      else
        ! sklearn.utils.sparsefuncs_fast.assign_rows_csr overwrites duplicates.
        values(c)=x%data(e)
      end if
    end do
  end function
  function initialize_sparse(self,x,w,rng)result(centers)
    class(mini_batch_kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::w(:)
    type(legacy_random_state),intent(inout)::rng
    real(dp)::centers(self%n_clusters,x%n_cols)
    real(dp),allocatable::v(:),seeded(:,:)
    integer,allocatable::subset(:),ids(:)
    type(csr_matrix)::z
    integer::j
    if(self%effective_init<x%n_rows)then
      subset=draw_indices(rng,x%n_rows,self%effective_init);z=csr_rows(x,subset);v=w(subset)
    else
      z=x;v=w
    end if
    if(allocated(self%initial_centers))then
      centers=self%initial_centers;return
    end if
    if(self%init=='callable')then
      seeded=self%init_csr_callback(z,self%n_clusters,rng)
      call check_x(seeded)
      call require(all(shape(seeded)==[self%n_clusters,x%n_cols]),'MiniBatchKMeans callback center shape mismatch')
      centers=seeded;return
    end if
    if(self%init=='random')then
      ids=weighted_draw_sparse(rng,v,self%n_clusters)
      do j=1,self%n_clusters;centers(j,:)=csr_row(z,ids(j),.true.);end do
    else
      call kmeans_plusplus_state(z,self%n_clusters,rng,seeded,v);centers=seeded
    end if
  end function

  function weighted_draw_sparse(rng,w,k) result(ids)
    type(legacy_random_state), intent(inout) :: rng
    real(dp), intent(in) :: w(:)
    integer, intent(in) :: k
    integer :: ids(k),batch(k),found,i,j,needed,index
    real(dp) :: remaining(size(w)),cdf(size(w)),u
    call require(boosting_sum(w)/=0,'MiniBatchKMeans initialization subset needs nonzero total weight')
    remaining=w/boosting_sum(w)
    call require(all(ieee_is_finite(remaining)).and.all(remaining>=0),'MiniBatchKMeans invalid random probabilities')
    call require(count(remaining>0)>=k,'MiniBatchKMeans random init needs enough positive-probability rows')
    found=0
    do while(found<k)
      if(found>0) remaining(ids(:found))=0
      cdf=remaining
      do i=2,size(w)
        cdf(i)=cdf(i-1)+cdf(i)
      end do
      cdf=cdf/cdf(size(w)); needed=k-found
      do j=1,needed
        u=rng%uniform(); index=size(w)
        do i=1,size(w)
          if(u<cdf(i)) then
            index=i; exit
          end if
        end do
        batch(j)=index
      end do
      ! np.unique(...,return_index=True), reordered by first occurrence.
      do j=1,needed
        if(any(batch(:j-1)==batch(j))) cycle
        found=found+1; ids(found)=batch(j)
      end do
    end do
  end function
  subroutine parameters_sparse(self,x)
    class(mini_batch_kmeans), intent(inout) :: self
    type(csr_matrix),intent(in)::x
    type(standard_scaler)::scaler
    integer :: n
    integer(int64) :: initial_size
    call sparse_check(x); n=x%n_rows
    call require(self%n_clusters>=1.and.self%n_clusters<=n,'invalid MiniBatchKMeans n_clusters')
    call require(self%max_iter>0.and.self%batch_size>0,'invalid MiniBatchKMeans iteration or batch size')
    call require(self%n_init>=0.and.self%init_size>=0,'invalid MiniBatchKMeans initialization controls')
    call require(self%max_no_improvement>=-1,'invalid MiniBatchKMeans no-improvement limit')
    call require(self%random_state>=0,'MiniBatchKMeans seed must be nonnegative')
    call require(ieee_is_finite(self%tol),'MiniBatchKMeans tolerance must be finite and nonnegative')
    call require(self%tol>=0,'MiniBatchKMeans tolerance must be finite and nonnegative')
    call require(ieee_is_finite(self%reassignment_ratio),'MiniBatchKMeans reassignment ratio must be finite and nonnegative')
    call require(self%reassignment_ratio>=0,'MiniBatchKMeans reassignment ratio must be finite and nonnegative')
    call require(self%init=='random'.or.self%init=='k-means++'.or.self%init=='callable','unknown MiniBatchKMeans initialization')
    if(self%init=='callable')then
      call require(associated(self%init_csr_callback),'MiniBatchKMeans initializer callback is not associated for this storage')
      call require(.not.allocated(self%initial_centers),'MiniBatchKMeans callback and fixed centers are mutually exclusive')
    end if
    self%effective_n_init=self%n_init
    if(self%n_init==0) then
      self%effective_n_init=1
      if(self%init=='random'.or.self%init=='callable') self%effective_n_init=3
    end if
    if(allocated(self%initial_centers)) then
      call require(all(shape(self%initial_centers)==[self%n_clusters,x%n_cols]), &
        'MiniBatchKMeans initial center shape mismatch')
      call require(all(ieee_is_finite(self%initial_centers)),'MiniBatchKMeans initial centers must be finite')
      self%effective_n_init=1
    end if
    self%effective_batch=min(self%batch_size,n); initial_size=self%init_size
    if(self%init_size==0) then
      initial_size=3_int64*self%effective_batch
      if(initial_size<self%n_clusters) initial_size=3_int64*self%n_clusters
    else if(self%init_size<self%n_clusters) then
      initial_size=3_int64*self%n_clusters
    end if
    self%effective_init=int(min(initial_size,int(n,int64)))
    self%scaled_tol=0
    if(self%tol>0) then
      scaler%with_mean=.false.;call scaler%fit(x)
      self%scaled_tol=boosting_sum(scaler%var_)/x%n_cols*self%tol
    end if
    self%n_features_in_=x%n_cols
  end subroutine
  subroutine update_sparse(self,x,w,rng,batch_inertia,shift)
    class(mini_batch_kmeans), intent(inout) :: self
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::w(:)
    type(legacy_random_state), intent(inout) :: rng
    real(dp), intent(out) :: batch_inertia,shift
    real(dp) :: old(size(self%cluster_centers_,1),x%n_cols),mass,min_count
    logical :: reassign(self%n_clusters),try_reassign
    integer :: labels(size(w)),order(self%n_clusters),i,j,k,t,number,e
    integer, allocatable :: pool(:)
    old=self%cluster_centers_; labels=kmeans_labels(x,old)+1; batch_inertia=0
    self%since_reassign=self%since_reassign+self%effective_batch
    try_reassign=any(self%counts_==0).or.self%since_reassign>=10_int64*self%n_clusters
    if(try_reassign) self%since_reassign=0
    batch_inertia=kmeans_inertia(x,old,w)
    do j=1,self%n_clusters
      mass=sum(w,mask=labels==j)
      if(mass<=0) cycle
      self%cluster_centers_(j,:)=old(j,:)*self%counts_(j)
      do i=1,size(w)
        if(labels(i)/=j)cycle
        do e=x%indptr(i),x%indptr(i+1)-1
          self%cluster_centers_(j,x%indices(e))=self%cluster_centers_(j,x%indices(e))+x%data(e)*w(i)
        end do
      end do
      self%counts_(j)=self%counts_(j)+mass
      self%cluster_centers_(j,:)=self%cluster_centers_(j,:)*(1/self%counts_(j))
    end do
    if(try_reassign.and.self%reassignment_ratio>0) then
      reassign=self%counts_<self%reassignment_ratio*maxval(self%counts_)
      if(count(reassign)>size(w)/2) then
        order=numpy_argsort(self%counts_)
        reassign(order(size(w)/2+1:))=.false.
      end if
      number=count(reassign)
      if(number>0) then
        call require(number<self%n_clusters,'MiniBatchKMeans reassignment would reset every cluster')
        pool=permutation(rng,size(w)); k=0; min_count=minval(self%counts_,mask=.not.reassign)
        do j=1,self%n_clusters
          if(.not.reassign(j)) cycle
          k=k+1; self%cluster_centers_(j,:)=csr_row(x,pool(k),.false.); self%counts_(j)=min_count
        end do
      end if
    end if
    shift=sum((old-self%cluster_centers_)**2)
  end subroutine
  subroutine fit_sparse(self,x,sample_weight,random_state_stream)
    class(mini_batch_kmeans), intent(inout) :: self
    type(csr_matrix),intent(in)::x
    real(dp), optional, intent(in) :: sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    type(legacy_random_state) :: rng
    real(dp) :: w(x%n_rows),best,value,batch_inertia,shift,ewa,minimum,alpha
    real(dp), allocatable :: centers(:,:)
    integer, allocatable :: ids(:),valid(:)
    integer :: n,trial,no_improvement
    integer(int64) :: step,steps
    logical :: have_minimum,have_ewa
    call parameters_sparse(self,x); n=x%n_rows; w=sparse_weights(n,sample_weight)
    call rng%seed(self%random_state)
    if(present(random_state_stream))rng=random_state_stream
    valid=draw_indices(rng,n,self%effective_init);best=huge(1._dp)
    do trial=1,self%effective_n_init
      centers=initialize_sparse(self,x,w,rng); value=kmeans_inertia(csr_rows(x,valid),centers,w(valid))
      if(trial==1.or.value<best) then
        best=value; self%cluster_centers_=centers
      end if
    end do
    self%counts_=spread(0._dp,1,self%n_clusters); self%since_reassign=0
    steps=int(self%max_iter,int64)*n/self%effective_batch; have_ewa=.false.; have_minimum=.false.
    no_improvement=0; ewa=0; minimum=0; self%converged_=.false.
    do step=1,steps
      ids=draw_indices(rng,n,self%effective_batch)
      call update_sparse(self,csr_rows(x,ids),w(ids),rng,batch_inertia,shift)
      if(step==1) cycle
      batch_inertia=batch_inertia/self%effective_batch
      if(.not.have_ewa) then
        ewa=batch_inertia; have_ewa=.true.
      else
        alpha=min(1._dp,2._dp*self%effective_batch/(n+1))
        ewa=ewa*(1-alpha)+batch_inertia*alpha
      end if
      if(self%scaled_tol>0.and.shift<=self%scaled_tol) then
        self%converged_=.true.; exit
      end if
      if(.not.have_minimum.or.ewa<minimum) then
        minimum=ewa; have_minimum=.true.; no_improvement=0
      else
        no_improvement=no_improvement+1
      end if
      if(self%max_no_improvement>=0.and.no_improvement>=self%max_no_improvement) then
        self%converged_=.true.; exit
      end if
    end do
    self%n_steps_=min(step,steps); self%n_iter_=int((self%n_steps_*self%effective_batch+n-1)/n)
    self%has_inertia_=self%compute_labels.or.have_ewa
    if(self%compute_labels) then
      self%labels_=kmeans_labels(x,self%cluster_centers_); self%inertia_=kmeans_inertia(x,self%cluster_centers_,w)
    else
      if(allocated(self%labels_)) deallocate(self%labels_)
      self%inertia_=ewa*n
    end if
    if(present(random_state_stream))random_state_stream=rng
  end subroutine
  subroutine partial_fit_sparse(self,x,sample_weight,random_state_stream)
    class(mini_batch_kmeans), intent(inout) :: self
    type(csr_matrix),intent(in)::x
    real(dp), optional, intent(in) :: sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    real(dp) :: w(x%n_rows),value,shift
    ! Use a local RNG copy to avoid aliasing self and its RNG component in update.
    type(legacy_random_state) :: rng
    call sparse_check(x); w=sparse_weights(x%n_rows,sample_weight)
    if(.not.allocated(self%cluster_centers_)) call parameters_sparse(self,x)
    if(present(random_state_stream))then
      rng=random_state_stream
    else
      if(.not.self%rng_ready)then
        call self%rng%seed(self%random_state);self%rng_ready=.true.
      end if
      rng=self%rng
    end if
    if(.not.allocated(self%cluster_centers_)) then
      self%cluster_centers_=initialize_sparse(self,x,w,rng)
      self%counts_=spread(0._dp,1,self%n_clusters); self%since_reassign=0; self%n_steps_=0
    else
      call require(x%n_cols==self%n_features_in_,'MiniBatchKMeans query feature count mismatch')
      call require(size(self%cluster_centers_,1)==self%n_clusters,'MiniBatchKMeans n_clusters changed after fitting')
    end if
    call update_sparse(self,x,w,rng,value,shift); self%rng=rng
    if(self%compute_labels) then
      self%labels_=kmeans_labels(x,self%cluster_centers_); self%inertia_=kmeans_inertia(x,self%cluster_centers_,w)
      self%has_inertia_=.true.
    end if
    self%n_steps_=self%n_steps_+1
    self%rng_ready=.true.
    if(present(random_state_stream))random_state_stream=rng
  end subroutine

  subroutine query_check_sparse(self,x)
    class(mini_batch_kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    call require(allocated(self%cluster_centers_),'MiniBatchKMeans is not fitted')
    call sparse_check(x)
    call require(x%n_cols==self%n_features_in_,'MiniBatchKMeans query feature count mismatch')
  end subroutine
  function predict_sparse(self,x)result(labels)
    class(mini_batch_kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer::labels(x%n_rows)
    call query_check_sparse(self,x);labels=kmeans_labels(x,self%cluster_centers_)
  end function
  function transform_sparse(self,x)result(values)
    class(mini_batch_kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    call query_check_sparse(self,x);values=kmeans_distances(x,self%cluster_centers_)
  end function
  real(dp)function score_sparse(self,x,sample_weight)result(value)
    class(mini_batch_kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    call query_check_sparse(self,x)
    value=-kmeans_inertia(x,self%cluster_centers_,sparse_weights(x%n_rows,sample_weight))
  end function
  function fit_predict_sparse(self,x,sample_weight,random_state_stream)result(labels)
    class(mini_batch_kmeans),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    integer::labels(x%n_rows)
    call require(self%compute_labels,'MiniBatchKMeans fit_predict requires compute_labels')
    call self%fit(x,sample_weight,random_state_stream);labels=self%labels_
  end function
  function fit_transform_sparse(self,x,sample_weight,random_state_stream)result(values)
    class(mini_batch_kmeans),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    real(dp),allocatable::values(:,:)
    call self%fit(x,sample_weight,random_state_stream);values=self%transform(x)
  end function
end module
