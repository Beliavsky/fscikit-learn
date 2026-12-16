! Dense/CSR OPTICS and Xi extraction, following scikit-learn 1.6.1 cluster/_optics.py.
! See THIRD_PARTY_NOTICES.md for the retained BSD attribution.
module sklearn_optics
  use sklearn_distance_metrics,only:get_metric
  use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
  use sklearn_pairwise_distances,only:public_distances=>pairwise_distances
  use sklearn_common, only: dp,require,check_x
  use sklearn_model_distances, only: pairwise_distances
  use sklearn_sparse,only:csr_matrix
  use sklearn_dbscan,only:precomputed_sparse_diagonal
  use sklearn_neighbors,only:nearest_neighbors
  use sklearn_neighbor_sparse_query,only:sparse_kneighbors
  use sklearn_pairwise_chunks,only:pairwise_distances_chunked,pairwise_distance_iterator,distance_chunk
  use sklearn_kernel_dispatch,only:kernel_blas_dot,kernel_blas_inner_product
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_positive_inf
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status, &
    ieee_set_halting_mode,ieee_all
  implicit none
  private
  public :: optics,cluster_optics_dbscan,cluster_optics_xi,compute_optics_graph,optics_graph_result
  type :: optics_graph_result
    integer :: min_samples=0
    logical :: all_unreachable=.false.
    integer,allocatable :: ordering(:),predecessor(:)
    real(dp),allocatable :: core_distances(:),reachability(:)
    integer::core_batch_rows=0,core_batches=0
    logical::core_memory_exceeded=.false.
  end type
  abstract interface
    function graph_distance(x,y)result(value)
      import dp
      real(dp),intent(in)::x(:),y(:)
      real(dp)::value
    end function
    function graph_row(point,update,eligible)result(row)
      import dp
      integer,intent(in)::point
      logical,intent(in)::update
      logical,optional,intent(in)::eligible(:)
      real(dp),allocatable::row(:)
    end function
  end interface
  interface compute_optics_graph
    module procedure compute_graph_integer,compute_graph_fraction,compute_graph_csr,compute_graph_csr_fraction
  end interface
  type :: optics
    type(neighbor_metric_parameters)::metric_params
    procedure(graph_distance),pointer,nopass::metric_function=>null()
    character(16)::algorithm='auto'
    integer::leaf_size=30
    integer :: n_features_in_=0,min_samples=5,min_cluster_size=0,min_samples_=0,min_cluster_size_=0
    real(dp) :: min_samples_fraction=-1,min_cluster_fraction=-1
    real(dp) :: max_eps=huge(1._dp),max_eps_=0,eps=-1,xi=.05_dp,p=2
    character(16) :: metric='minkowski',cluster_method='xi'
    logical :: predecessor_correction=.true.
    integer, allocatable :: ordering_(:),predecessor_(:),labels_(:),cluster_hierarchy_(:,:)
    real(dp), allocatable :: reachability_(:),core_distances_(:)
    real(dp)::working_memory=1024._dp
    integer::core_batch_rows_=0,n_core_batches_=0
    logical::core_memory_exceeded_=.false.
  contains
    procedure,private::fit_dense=>optics_fit,fit_sparse=>optics_fit_sparse
    generic::fit=>fit_dense,fit_sparse
    procedure,private::fit_predict_dense=>optics_fit_predict,fit_predict_sparse=>optics_predict_sparse
    generic::fit_predict=>fit_predict_dense,fit_predict_sparse
  end type
contains
  subroutine optics_quiet(status)
    type(ieee_status_type),intent(out)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
  end subroutine

  function compute_dense_neighbors(x,min_samples,max_eps,metric,p,distance,metric_params,algorithm,leaf_size)result(graph)
    real(dp),target,intent(in)::x(:,:)
    integer,intent(in)::min_samples
    real(dp),optional,intent(in)::max_eps,p
    character(*),optional,intent(in)::metric,algorithm
    integer,optional,intent(in)::leaf_size
    procedure(graph_distance),optional::distance
    type(neighbor_metric_parameters),optional,intent(in)::metric_params
    type(optics_graph_result)::graph
    type(nearest_neighbors)::search
    type(neighbor_metric_parameters)::params
    real(dp),allocatable::core(:),distances(:,:)
    integer,allocatable::indices(:,:),radius_ids(:)
    real(dp)::radius,power
    character(32)::kind
    integer::n,first,last,chunk_rows,batches
    logical::exceeded
    call check_x(x);n=size(x,1)
    call require(min_samples>=2.and.min_samples<=n,'invalid OPTICS graph min_samples')
    radius=ieee_value(0._dp,ieee_positive_inf);if(present(max_eps))radius=max_eps
    call require(.not.ieee_is_nan(radius),'OPTICS graph max_eps must not be NaN')
    call require(radius>=0,'OPTICS graph max_eps must be nonnegative')
    kind='minkowski';if(present(metric))kind=metric
    if(.not.present(distance))call require(kind/='pyfunc','OPTICS requires a callable procedure rather than pyfunc metric name')
    power=2;if(present(p))power=p
    search%n_neighbors=min_samples;search%radius=radius;search%metric=kind;search%p=power
    if(present(algorithm))search%algorithm=algorithm
    if(present(leaf_size))search%leaf_size=leaf_size
    if(present(metric_params))params=metric_params
    search%metric_params=params
    if(present(distance))then
      call require(.not.params%configured(),'OPTICS callback keyword parameters require a matching native wrapper')
      call require(search%algorithm/='kd_tree','KDTree does not support callable metrics')
      if(search%algorithm=='auto')then
        search%algorithm='brute'
        if(size(x,2)<=15.and.min_samples<n/2)search%algorithm='ball_tree'
      end if
      search%metric_object=get_metric(distance)
    end if
    call search%fit(x)
    chunk_rows=optics_core_rows(n,min_samples,1024._dp,exceeded)
    allocate(core(n));batches=0;first=1
    do while(first<=n)
      last=first+min(chunk_rows,n-first+1)-1
      call search%kneighbors(x(first:last,:),distances,indices)
      core(first:last)=distances(:,min_samples);batches=batches+1
      deallocate(distances,indices);first=last+1
    end do
    graph=build_graph(n,min_samples,radius,rows,core,.true.)
  contains
    function rows(point,update,eligible)result(row)
      integer,intent(in)::point
      logical,intent(in)::update
      logical,optional,intent(in)::eligible(:)
      real(dp),allocatable::row(:),d(:,:)
      integer,allocatable::ids(:)
      type(csr_matrix)::edges
      integer::j
      allocate(row(n));row=ieee_value(0._dp,ieee_positive_inf)
      if(.not.update)then
        if(present(distance).and.search%fit_method_=='brute')then
          d=public_distances(x(point:point,:),x,distance);row=d(1,:);radius_ids=[(j,j=1,n)];return
        end if
        edges=search%radius_neighbors_graph(x(point:point,:),radius,mode='distance')
        radius_ids=edges%indices
        do j=1,size(edges%data);row(edges%indices(j))=edges%data(j);end do
      else
        call require(present(eligible),'OPTICS dense update requires eligible rows')
        ids=pack(radius_ids,eligible(radius_ids))
        if(present(distance))then
          d=public_distances(x(point:point,:),x(ids,:),distance)
        else if(kind=='precomputed')then
          row(ids)=x(point,ids);return
        else if(allocated(params%covariance))then
          call require(.false.,'OPTICS pairwise update requires vector V or explicit VI')
        else if(kind=='minkowski'.and..not.allocated(params%p))then
          d=public_distances(x(point:point,:),x(ids,:),kind,power,w=params%w,v=params%v,vi=params%vi)
        else
          d=public_distances(x(point:point,:),x(ids,:),kind,p=params%p,w=params%w,v=params%v,vi=params%vi)
        end if
        row(ids)=d(1,:)
      end if
    end function
  end function

  function compute_graph_integer(x,min_samples,max_eps,metric,p,distance,metric_params,algorithm,leaf_size)result(graph)
    real(dp),intent(in)::x(:,:)
    integer,intent(in)::min_samples
    real(dp),optional,intent(in)::max_eps,p
    character(*),optional,intent(in)::metric
    procedure(graph_distance),optional::distance
    type(neighbor_metric_parameters),optional,intent(in)::metric_params
    character(*),optional,intent(in)::algorithm
    integer,optional,intent(in)::leaf_size
    type(optics_graph_result)::graph
    character(32)::kind
    real(dp)::radius,power
    integer::n
    type(ieee_status_type)::status
    call optics_quiet(status)
    if(present(metric_params).or.present(algorithm).or.present(leaf_size))then
      graph=compute_dense_neighbors(x,min_samples,max_eps,metric,p,distance,metric_params,algorithm,leaf_size)
      call ieee_set_status(status);return
    end if
    if(present(metric))then
      if(.not.any(metric==[character(32)::'minkowski','euclidean','l2','sqeuclidean','manhattan', &
        'cityblock','l1','chebyshev','cosine','precomputed']))then
        graph=compute_dense_neighbors(x,min_samples,max_eps,metric,p,distance,metric_params,algorithm,leaf_size)
        call ieee_set_status(status);return
      end if
    end if
    call check_x(x);n=size(x,1)
    call require(min_samples>=2.and.min_samples<=n,'invalid OPTICS graph min_samples')
    radius=ieee_value(0._dp,ieee_positive_inf);if(present(max_eps))radius=max_eps
    call require(.not.ieee_is_nan(radius),'OPTICS graph max_eps must not be NaN')
    call require(radius>=0,'OPTICS graph max_eps must be nonnegative')
    kind='minkowski';if(present(metric))kind=metric
    if(.not.present(distance))call require(kind/='pyfunc','OPTICS requires a callable procedure rather than pyfunc metric name')
    power=2;if(present(p))power=p
    if(.not.present(distance))then
      call require(any(kind==[character(32)::'minkowski','euclidean','l2','sqeuclidean','manhattan', &
        'cityblock','l1','chebyshev','cosine','precomputed']),'unsupported OPTICS graph metric')
      if(kind=='minkowski')then
        call require(.not.ieee_is_nan(power),'OPTICS graph p must not be NaN')
        call require(power>0,'OPTICS graph p must be positive')
      end if
      if(kind=='precomputed')then
        call require(size(x,2)==n,'OPTICS graph precomputed matrix must be square')
        call require(all(x>=0),'OPTICS graph distances must be nonnegative')
      end if
    end if
    graph=build_graph(n,min_samples,radius,rows)
    call ieee_set_status(status)
  contains
    function rows(point,update,eligible)result(row)
      integer,intent(in)::point
      logical,intent(in)::update
      logical,optional,intent(in)::eligible(:)
      real(dp),allocatable::row(:)
      real(dp)::nx,ny,product
      integer::j,k,count_pairs,pair_index
      allocate(row(n));row=0;count_pairs=n;pair_index=0
      if(present(eligible))count_pairs=count(eligible)
      if(present(distance))then
        do j=1,n
          row(j)=distance(x(point,:),x(j,:))
        end do
      else if(kind=='precomputed')then
        row=x(point,:)
      else
        do j=1,n
          if(present(eligible))then
            if(.not.eligible(j))cycle
          end if
          pair_index=pair_index+1
          select case(trim(kind))
          case('euclidean','l2')
            if(update)then
              nx=sum(x(point,:)**2);ny=sum(x(j,:)**2)
              product=kernel_blas_dot(x(point,:),x(j,:),1,count_pairs,1,pair_index)
            else
              nx=kernel_blas_inner_product(x(point,:),x(point,:))
              ny=kernel_blas_inner_product(x(j,:),x(j,:))
              product=kernel_blas_dot(x(point,:),x(j,:),n,n,point,j)
            end if
            row(j)=sqrt(max((nx-2*product)+ny,0._dp))
          case('sqeuclidean')
            if(update)then
              row(j)=sum((x(point,:)-x(j,:))**2)
            else
              nx=kernel_blas_inner_product(x(point,:),x(point,:))
              ny=kernel_blas_inner_product(x(j,:),x(j,:))
              product=kernel_blas_dot(x(point,:),x(j,:),n,n,point,j)
              row(j)=max((nx-2*product)+ny,0._dp)
            end if
          case('manhattan','cityblock','l1')
            row(j)=sum(abs(x(point,:)-x(j,:)))
          case('chebyshev')
            row(j)=maxval(abs(x(point,:)-x(j,:)))
          case('minkowski')
            if(.not.update.and.power==2)then
              nx=kernel_blas_inner_product(x(point,:),x(point,:))
              ny=kernel_blas_inner_product(x(j,:),x(j,:))
              product=kernel_blas_dot(x(point,:),x(j,:),n,n,point,j)
              row(j)=sqrt(max((-2*product+nx)+ny,0._dp))
            else if(ieee_is_finite(power))then
              row(j)=sum(abs(x(point,:)-x(j,:))**power)**(1/power)
            else
              row(j)=maxval(abs(x(point,:)-x(j,:)))
            end if
          case('cosine')
            nx=sqrt(sum(x(point,:)**2));ny=sqrt(sum(x(j,:)**2));product=0
            if(nx<10*epsilon(nx))nx=1
            if(ny<10*epsilon(ny))ny=1
            if(nx>0.and.ny>0)then
              if(update)then
                product=kernel_blas_dot(x(point,:)/nx,x(j,:)/ny,1,count_pairs,1,pair_index)
              else
                product=kernel_blas_dot(x(point,:)/nx,x(j,:)/ny,n,n,point,j)
              end if
            end if
            row(j)=min(2._dp,max(0._dp,1-product))
          end select
        end do
        if(.not.update)row(point)=0
      end if
      call require(all(ieee_is_finite(row)),'OPTICS graph metric returned nonfinite distances')
      call require(all(row>=0),'OPTICS graph metric returned negative distances')
    end function
  end function

  function compute_graph_fraction(x,min_samples,max_eps,metric,p,distance,metric_params,algorithm,leaf_size)result(graph)
    real(dp),intent(in)::x(:,:),min_samples
    real(dp),optional,intent(in)::max_eps,p
    character(*),optional,intent(in)::metric
    procedure(graph_distance),optional::distance
    type(neighbor_metric_parameters),optional,intent(in)::metric_params
    character(*),optional,intent(in)::algorithm
    integer,optional,intent(in)::leaf_size
    type(optics_graph_result)::graph
    type(ieee_status_type)::status
    call optics_quiet(status)
    call require(ieee_is_finite(min_samples),'OPTICS graph sample fraction must be finite')
    call require(min_samples>=0.and.min_samples<=1,'OPTICS graph sample fraction must be in [0,1]')
    graph=compute_graph_integer(x,max(2,int(min_samples*size(x,1))),max_eps,metric,p,distance,metric_params,algorithm,leaf_size)
    call ieee_set_status(status)
  end function

  real(dp)function kth_distance(row,k)result(value)
    real(dp),intent(in)::row(:)
    integer,intent(in)::k
    real(dp)::heap(k)
    integer::i
    heap=row(:k)
    do i=k/2,1,-1
      call sift_max(heap,i)
    end do
    do i=k+1,size(row)
      if(row(i)<heap(1))then
        heap(1)=row(i);call sift_max(heap,1)
      end if
    end do
    value=heap(1)
  end function
  subroutine sift_max(heap,start)
    real(dp),intent(inout)::heap(:)
    integer,intent(in)::start
    integer::parent,child
    real(dp)::value
    parent=start;value=heap(parent)
    do while(parent<=size(heap)/2)
      child=2*parent
      if(child<size(heap))then
        if(heap(child+1)>heap(child))child=child+1
      end if
      if(value>=heap(child))exit
      heap(parent)=heap(child);parent=child
    end do
    heap(parent)=value
  end subroutine
  function build_graph(n,min_samples,max_eps,rows,initial_core,radius_required)result(graph)
    integer,intent(in)::n,min_samples
    real(dp),intent(in)::max_eps
    procedure(graph_row)::rows
    real(dp),optional,intent(in)::initial_core(:)
    logical,optional,intent(in)::radius_required
    logical::sparse_radius
    type(optics_graph_result)::graph
    real(dp),allocatable::row(:),radius_row(:)
    logical::processed(n),eligible(n)
    integer::i,j,t,point
    real(dp)::rd,inf
    inf=ieee_value(0._dp,ieee_positive_inf)
    sparse_radius=.false.;if(present(radius_required))sparse_radius=radius_required
    graph%min_samples=min_samples
    allocate(graph%ordering(n),graph%predecessor(n),graph%reachability(n),graph%core_distances(n))
    graph%reachability=inf;graph%predecessor=-1;processed=.false.
    do i=1,n
      if(present(initial_core))then
        rd=initial_core(i)
      else
        row=rows(i,.false.);rd=kth_distance(row,min_samples)
      end if
      if(rd>max_eps)rd=inf
      graph%core_distances(i)=rounded(rd)
    end do
    do t=1,n
      point=0
      do i=1,n
        if(processed(i))cycle
        if(point==0)then
          point=i
        else if(graph%reachability(i)<graph%reachability(point))then
          point=i
        end if
      end do
      graph%ordering(t)=point;processed(point)=.true.
      if(.not.ieee_is_finite(graph%core_distances(point)))cycle
      eligible=.not.processed
      if(ieee_is_finite(max_eps).or.sparse_radius)then
        radius_row=rows(point,.false.);eligible=eligible.and.radius_row<=max_eps
        if(sparse_radius)eligible=eligible.and.ieee_is_finite(radius_row)
      end if
      if(.not.any(eligible))cycle
      row=rows(point,.true.,eligible)
      do j=1,n
        if(.not.eligible(j))cycle
        rd=rounded(max(graph%core_distances(point),row(j)))
        if(rd<graph%reachability(j))then
          graph%reachability(j)=rd;graph%predecessor(j)=point
        end if
      end do
    end do
    graph%all_unreachable=all(.not.ieee_is_finite(graph%reachability))
  end function

  integer function resolved_size(count,fraction,n,automatic) result(k)
    integer, intent(in) :: count,n,automatic
    real(dp), intent(in) :: fraction
    call require(ieee_is_finite(fraction),'nonfinite OPTICS size fraction')
    call require(fraction==-1 .or. (fraction>=0 .and. fraction<=1),'invalid OPTICS size fraction')
    k=count
    if(k==0) k=automatic
    if(fraction>=0) k=max(2,int(fraction*n))
    call require(k>=2 .and. k<=n,'invalid OPTICS sample or cluster size')
  end function

  real(dp) function rounded(x) result(y)
    real(dp), intent(in) :: x
    real(dp) :: z,a,b
    y=x
    if(.not.ieee_is_finite(x)) return
    if(x>huge(x)/1.e15_dp)then
      y=ieee_value(0._dp,ieee_positive_inf);return
    end if
    z=x*1.e15_dp; a=aint(z); b=z-a
    if(b>.5_dp) a=a+1
    if(b==.5_dp) then
      if(modulo(a,2._dp)/=0) a=a+1
    end if
    y=a/1.e15_dp
  end function

  subroutine optics_fit(self,x)
    class(optics), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(optics_graph_result)::graph
    integer :: n,i
    real(dp) :: inf,radius
    type(ieee_status_type)::status
    call optics_quiet(status)
    call check_x(x)
    n=size(x,1); inf=ieee_value(0._dp,ieee_positive_inf)
    self%min_samples_=resolved_size(self%min_samples,self%min_samples_fraction,n,self%min_samples)
    self%min_cluster_size_=resolved_size(self%min_cluster_size,self%min_cluster_fraction,n,self%min_samples_)
    call require(.not.ieee_is_nan(self%max_eps),'invalid OPTICS max_eps')
    call require(self%max_eps>=0,'invalid OPTICS max_eps')
    call require(.not.ieee_is_nan(self%eps),'invalid OPTICS eps')
    call require(self%eps==-1 .or. self%eps>=0,'invalid OPTICS eps')
    call require(ieee_is_finite(self%p),'invalid OPTICS Minkowski p')
    call require(self%p>=1,'invalid OPTICS Minkowski p')
    call require(trim(self%cluster_method)=='xi' .or. trim(self%cluster_method)=='dbscan', &
      'invalid OPTICS cluster_method')
    call require(ieee_is_finite(self%xi),'invalid OPTICS xi')
    call require(self%xi>=0 .and. self%xi<=1,'invalid OPTICS xi')
    self%max_eps_=self%max_eps
    if(self%max_eps==huge(1._dp)) self%max_eps_=inf
    if(trim(self%metric)=='precomputed'.and..not.associated(self%metric_function)) then
      call require(size(x,2)==n,'OPTICS distance matrix must be square')
      call require(all(x>=0),'OPTICS distances must be nonnegative')
    end if
    graph=compute_dense_neighbors(x,self%min_samples_,self%max_eps_,self%metric,self%p, &
      distance=self%metric_function,metric_params=self%metric_params,algorithm=self%algorithm,leaf_size=self%leaf_size)
    self%n_features_in_=size(x,2)
    call optics_set_graph(self,graph)
    call ieee_set_status(status)
  end subroutine

  function optics_fit_predict(self,x) result(labels)
    class(optics), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: labels(:)
    call self%fit(x)
    labels=self%labels_
  end function

  subroutine optics_set_graph(self,graph)
    class(optics),intent(inout)::self
    type(optics_graph_result),intent(in)::graph
    real(dp)::radius
    self%core_batch_rows_=graph%core_batch_rows;self%n_core_batches_=graph%core_batches
    self%core_memory_exceeded_=graph%core_memory_exceeded
    self%ordering_=graph%ordering;self%predecessor_=graph%predecessor
    self%reachability_=graph%reachability;self%core_distances_=graph%core_distances
    if(trim(self%cluster_method)=='xi') then
      call cluster_optics_xi(self%reachability_,self%predecessor_,self%ordering_,self%min_samples_, &
        self%labels_,self%cluster_hierarchy_,self%xi,self%min_cluster_size_,self%predecessor_correction)
    else
      radius=self%eps
      if(radius==-1) radius=self%max_eps_
      call require(radius<=self%max_eps_,'OPTICS eps exceeds max_eps')
      self%labels_=cluster_optics_dbscan(self%reachability_,self%core_distances_,self%ordering_,radius)
      if(allocated(self%cluster_hierarchy_)) deallocate(self%cluster_hierarchy_)
      allocate(self%cluster_hierarchy_(0,2))
    end if
  end subroutine

  subroutine optics_fit_sparse(self,x)
    class(optics),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(optics_graph_result)::graph
    type(csr_matrix)::prepared
    integer::n
    real(dp)::inf
    type(ieee_status_type)::status
    call optics_quiet(status)
    call optics_check_sparse(x);n=x%n_rows;inf=ieee_value(0._dp,ieee_positive_inf)
    self%min_samples_=resolved_size(self%min_samples,self%min_samples_fraction,n,self%min_samples)
    self%min_cluster_size_=resolved_size(self%min_cluster_size,self%min_cluster_fraction,n,self%min_samples_)
    call require(.not.ieee_is_nan(self%max_eps),'invalid OPTICS max_eps')
    call require(self%max_eps>=0,'invalid OPTICS max_eps')
    call require(.not.ieee_is_nan(self%eps),'invalid OPTICS eps')
    call require(self%eps==-1 .or. self%eps>=0,'invalid OPTICS eps')
    call require(ieee_is_finite(self%p),'invalid OPTICS Minkowski p')
    call require(self%p>=1,'invalid OPTICS Minkowski p')
    call require(trim(self%cluster_method)=='xi' .or. trim(self%cluster_method)=='dbscan', &
      'invalid OPTICS cluster_method')
    call require(ieee_is_finite(self%xi),'invalid OPTICS xi')
    call require(self%xi>=0 .and. self%xi<=1,'invalid OPTICS xi')
    self%max_eps_=self%max_eps
    if(self%max_eps==huge(1._dp)) self%max_eps_=inf
    if(self%metric=='precomputed'.and..not.associated(self%metric_function))then
      call require(x%n_rows==x%n_cols,'OPTICS precomputed distances must be square')
      prepared=precomputed_sparse_diagonal(x)
    else
      prepared=x
    end if
    graph=compute_graph_csr(prepared,self%min_samples_,self%max_eps_,self%metric,self%p,self%working_memory, &
      self%metric_params,self%algorithm,self%leaf_size,self%metric_function)
    self%n_features_in_=x%n_cols
    call optics_set_graph(self,graph)
    call ieee_set_status(status)
  end subroutine

  function optics_predict_sparse(self,x)result(labels)
    class(optics),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::labels(:)
    call self%fit(x);labels=self%labels_
  end function

  subroutine optics_check_sparse(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'OPTICS CSR input must be nonempty')
    call require(all(ieee_is_finite(x%data)),'OPTICS CSR input must be finite')
  end subroutine

  function optics_sparse_rows(x,ids)result(y)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::ids(:)
    type(csr_matrix)::y
    integer::i,nz,lo,hi,used
    y%n_rows=size(ids);y%n_cols=x%n_cols;nz=0
    do i=1,size(ids);nz=nz+x%indptr(ids(i)+1)-x%indptr(ids(i));end do
    allocate(y%indptr(size(ids)+1),y%indices(nz),y%data(nz));used=0;y%indptr(1)=1
    do i=1,size(ids)
      lo=x%indptr(ids(i));hi=x%indptr(ids(i)+1)-1;nz=hi-lo+1
      y%indices(used+1:used+nz)=x%indices(lo:hi);y%data(used+1:used+nz)=x%data(lo:hi)
      used=used+nz;y%indptr(i+1)=used+1
    end do
  end function

  integer function optics_core_rows(n,k,memory,exceeded)result(rows)
    ! sklearn utils/_chunking.py get_chunk_n_rows, using 16 bytes per neighbor.
    integer,intent(in)::n,k
    real(dp),intent(in)::memory
    logical,intent(out)::exceeded
    real(dp)::bytes,row_bytes,slots
    call require(ieee_is_finite(memory),'OPTICS working_memory must be finite')
    call require(abs(memory)<=huge(1._dp)/1048576._dp,'OPTICS working_memory byte conversion overflow')
    bytes=memory*1048576._dp;row_bytes=16._dp*k
    exceeded=bytes<row_bytes
    rows=1
    if(exceeded)return
    ! Removing the remainder before division preserves Python floor-division
    ! decisions immediately below an exact row-budget boundary.
    slots=anint((bytes-mod(bytes,row_bytes))/row_bytes)
    if(slots>=real(n,dp))then
      rows=n
    else
      rows=max(1,int(slots))
    end if
  end function

  function compute_graph_csr(x,min_samples,max_eps,metric,p,working_memory,metric_params,algorithm,leaf_size,distance)result(graph)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::min_samples
    real(dp),optional,intent(in)::max_eps,p,working_memory
    character(*),optional,intent(in)::metric
    type(neighbor_metric_parameters),optional,intent(in)::metric_params
    character(*),optional,intent(in)::algorithm
    integer,optional,intent(in)::leaf_size
    procedure(graph_distance),optional::distance
    type(optics_graph_result)::graph
    type(nearest_neighbors)::search
    type(csr_matrix),target::work,query_batch
    real(dp),allocatable::distances(:,:),core(:)
    integer,allocatable::indices(:,:)
    real(dp)::radius,power,memory
    character(32)::kind
    integer::n,first,last,batch_rows,batches,i
    logical::exceeded
    type(ieee_status_type)::status
    call optics_quiet(status)
    call optics_check_sparse(x);n=x%n_rows
    call require(min_samples>=2.and.min_samples<=n,'invalid OPTICS graph min_samples')
    radius=ieee_value(0._dp,ieee_positive_inf);if(present(max_eps))radius=max_eps
    call require(.not.ieee_is_nan(radius),'OPTICS graph max_eps must not be NaN')
    call require(radius>=0,'OPTICS graph max_eps must be nonnegative')
    kind='minkowski';if(present(metric))kind=metric
    if(.not.present(distance))call require(kind/='pyfunc','OPTICS requires a callable procedure rather than pyfunc metric name')
    power=2;if(present(p))power=p
    call require(.not.ieee_is_nan(power),'OPTICS graph p must not be NaN')
    call require(power>0,'OPTICS graph p must be positive')
    work=x;search%n_neighbors=min_samples;search%metric=kind;search%p=power;search%radius=radius
    if(present(algorithm))search%algorithm=algorithm
    if(present(leaf_size))search%leaf_size=leaf_size
    if(present(metric_params))search%metric_params=metric_params
    if(present(distance))then
      call require(search%algorithm/='kd_tree','KDTree does not support callable metrics')
      call require(.not.search%metric_params%configured(),'OPTICS callback keyword parameters require a matching native wrapper')
      search%metric_object=get_metric(distance)
    end if
    call search%fit(work)
    memory=1024._dp;if(present(working_memory))memory=working_memory
    batch_rows=optics_core_rows(n,min_samples,memory,exceeded)
    allocate(core(n));batches=0
    first=1
    do while(first<=n)
      last=first+min(batch_rows,n-first+1)-1
      query_batch=optics_sparse_rows(work,[(i,i=first,last)])
      if(present(distance))then
        ! A callable neighbor metric uses pairwise callbacks. DistanceMetric's
        ! separate PyFunc CSR API deliberately retains its Source sentinel.
        distances=public_distances(query_batch,work,distance)
        do i=1,last-first+1;core(first+i-1)=kth_distance(distances(i,:),min_samples);end do
      else
        call search%kneighbors(query_batch,distances,indices)
        core(first:last)=distances(:,min_samples)
        deallocate(indices)
      end if
      batches=batches+1;deallocate(distances);first=last+1
    end do
    query_batch=csr_matrix()
    graph=build_graph(n,min_samples,radius,rows,core,.true.)
    graph%core_batch_rows=batch_rows;graph%core_batches=batches;graph%core_memory_exceeded=exceeded
    call ieee_set_status(status)
  contains
    function rows(point,update,eligible)result(row)
      integer,intent(in)::point
      logical,intent(in)::update
      logical,optional,intent(in)::eligible(:)
      real(dp),allocatable::row(:),pair_distances(:,:)
      integer,allocatable::pair_indices(:,:)
      type(csr_matrix),target::query,reference
      type(csr_matrix)::edges
      type(pairwise_distance_iterator)::iterator
      type(distance_chunk)::chunk
      integer,allocatable::ids(:)
      integer::i,z
      allocate(row(n));row=ieee_value(0._dp,ieee_positive_inf)
      query=optics_sparse_rows(work,[point])
      if(.not.update)then
        if(present(distance))then
          pair_distances=public_distances(query,work,distance);row=pair_distances(1,:);return
        end if
        edges=search%radius_neighbors_graph(query,radius,mode='distance')
        do z=1,size(edges%data);row(edges%indices(z))=edges%data(z);end do
      else
        call require(present(eligible),'OPTICS sparse update requires eligible rows')
        ids=pack([(i,i=1,n)],eligible)
        if(kind=='precomputed'.and..not.present(distance))then
          row=0
          do z=work%indptr(point),work%indptr(point+1)-1
            i=work%indices(z);row(i)=row(i)+work%data(z)
          end do
        else
          call require(kind/='minkowski'.or.present(distance),'OPTICS sparse Minkowski reachability updates are unsupported by sklearn')
          reference=optics_sparse_rows(work,ids)
          if(present(distance))then
            pair_distances=public_distances(query,reference,distance);row(ids)=pair_distances(1,:)
          else if(present(metric_params))then
            pair_distances=public_distances(query,reference,metric=kind,p=metric_params%p, &
              w=metric_params%w,v=metric_params%v,vi=metric_params%vi);row(ids)=pair_distances(1,:)
          else if(kind=='cosine'.or.kind=='euclidean'.or.kind=='l2')then
            if(kind=='cosine')then
              call sparse_kneighbors(reference,query,pair_distances,pair_indices,size(ids),'cosine')
            else
              call sparse_kneighbors(reference,query,pair_distances,pair_indices,size(ids),'euclidean')
            end if
            row(ids(pair_indices(1,:)))=pair_distances(1,:)
          else
            iterator=pairwise_distances_chunked(query,reference,metric=kind,working_memory=1._dp)
            call require(iterator%next(chunk),'OPTICS sparse distance update was empty')
            row(ids)=chunk%distance%values(1,:)
          end if
        end if
        if(.not.present(distance))call require(all(ieee_is_finite(row(ids))),'OPTICS sparse update returned nonfinite distances')
      end if
    end function
  end function

  function compute_graph_csr_fraction(x,min_samples,max_eps,metric,p,working_memory,metric_params,algorithm,leaf_size,distance)result(graph)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::min_samples
    real(dp),optional,intent(in)::max_eps,p,working_memory
    character(*),optional,intent(in)::metric
    type(neighbor_metric_parameters),optional,intent(in)::metric_params
    character(*),optional,intent(in)::algorithm
    integer,optional,intent(in)::leaf_size
    procedure(graph_distance),optional::distance
    type(optics_graph_result)::graph
    type(ieee_status_type)::status
    call optics_quiet(status)
    call require(ieee_is_finite(min_samples),'OPTICS graph sample fraction must be finite')
    call require(min_samples>=0.and.min_samples<=1,'OPTICS graph sample fraction must be in [0,1]')
    graph=compute_graph_csr(x,max(2,int(min_samples*x%n_rows)),max_eps,metric,p,working_memory,metric_params,algorithm,leaf_size,distance)
    call ieee_set_status(status)
  end function

  subroutine validate_graph(reachability,ordering)
    real(dp), intent(in) :: reachability(:)
    integer, intent(in) :: ordering(:)
    integer :: i,n
    n=size(reachability)
    call require(n>=2 .and. size(ordering)==n,'invalid OPTICS graph shape')
    call require(.not.any(ieee_is_nan(reachability)),'invalid OPTICS reachability')
    call require(all(reachability>=0),'invalid OPTICS reachability')
    call require(all(ordering>=1) .and. all(ordering<=n),'invalid OPTICS ordering')
    do i=1,n
      call require(count(ordering==i)==1,'invalid OPTICS ordering')
    end do
  end subroutine

  function cluster_optics_dbscan(reachability,core_distances,ordering,eps) result(labels)
    real(dp), intent(in) :: reachability(:),core_distances(:),eps
    integer, intent(in) :: ordering(:)
    integer, allocatable :: labels(:)
    integer :: t,i,k
    logical :: far,near
    type(ieee_status_type)::status
    call optics_quiet(status)
    call validate_graph(reachability,ordering)
    call require(size(core_distances)==size(ordering),'invalid OPTICS core distance shape')
    call require(.not.any(ieee_is_nan(core_distances)),'invalid OPTICS core distances')
    call require(all(core_distances>=0),'invalid OPTICS core distances')
    call require(.not.ieee_is_nan(eps),'invalid OPTICS extraction eps')
    call require(eps>=0,'invalid OPTICS extraction eps')
    allocate(labels(size(ordering))); k=-1
    do t=1,size(ordering)
      i=ordering(t); far=reachability(i)>eps; near=core_distances(i)<=eps
      if(far .and. near) k=k+1
      labels(i)=k
      if(far .and. .not.near) labels(i)=-1
    end do
    call ieee_set_status(status)
  end function

  integer function extend_region(steep,xward,start,min_samples) result(last)
    logical, intent(in) :: steep(:),xward(:)
    integer, intent(in) :: start,min_samples
    integer :: i,nonsteep
    last=start; nonsteep=0
    do i=start,size(steep)
      if(steep(i)) then
        nonsteep=0; last=i
      else if(.not.xward(i)) then
        nonsteep=nonsteep+1
        if(nonsteep>min_samples) return
      else
        return
      end if
    end do
  end function

  subroutine cluster_optics_xi(reachability,predecessor,ordering,min_samples,labels,clusters, &
      xi,min_cluster_size,predecessor_correction)
    real(dp), intent(in) :: reachability(:)
    integer, intent(in) :: predecessor(:),ordering(:),min_samples
    integer, allocatable, intent(out) :: labels(:),clusters(:,:)
    real(dp), intent(in), optional :: xi
    integer, intent(in), optional :: min_cluster_size
    logical, intent(in), optional :: predecessor_correction
    real(dp), allocatable :: r(:),dm(:)
    integer, allocatable :: ds(:),de(:),buffer(:,:),grown(:,:),ordered_labels(:),pred(:)
    logical, allocatable :: su(:),sd(:),up(:),down(:)
    integer :: n,csize,i,j,index,ns,ne,first,last,cs,ce,nc,begin_block,k,a,b,tmp(2),label
    real(dp) :: xc,mib,dmax,xival
    logical :: correction,valid
    type(ieee_status_type)::status
    call optics_quiet(status)
    call validate_graph(reachability,ordering)
    n=size(ordering); csize=min_samples; xival=.05_dp; correction=.true.
    if(present(xi)) xival=xi
    if(present(min_cluster_size)) csize=min_cluster_size
    if(present(predecessor_correction)) correction=predecessor_correction
    call require(ieee_is_finite(xival),'invalid OPTICS xi')
    call require(xival>=0 .and. xival<1,'invalid OPTICS xi')
    call require(min_samples>=2 .and. min_samples<=n,'invalid OPTICS sample or cluster size')
    call require(csize>=2 .and. csize<=n,'invalid OPTICS sample or cluster size')
    call require(size(predecessor)==n,'invalid OPTICS predecessor shape')
    call require(all(predecessor==-1 .or. (predecessor>=1 .and. predecessor<=n)), &
      'invalid OPTICS predecessor')
    allocate(r(n+1),dm(n),ds(n),de(n),buffer(n,2),su(n),sd(n),up(n),down(n))
    r(:n)=reachability(ordering); r(n+1)=ieee_value(0._dp,ieee_positive_inf)
    pred=predecessor(ordering); xc=1-xival
    su=.false.; sd=.false.; up=.false.; down=.false.
    do i=1,n
      if(.not.ieee_is_finite(r(i)) .and. .not.ieee_is_finite(r(i+1))) cycle
      if(r(i)==0 .and. r(i+1)==0) cycle
      up(i)=r(i)<r(i+1); down(i)=r(i)>r(i+1)
      su(i)=r(i)<=xc*r(i+1); sd(i)=xc*r(i)>=r(i+1)
    end do
    index=1; mib=0; ns=0; nc=0
    do i=1,n
      if(.not.(su(i) .or. sd(i)) .or. i<index) cycle
      mib=max(mib,maxval(r(index:i)))
      ne=0
      if(ieee_is_finite(mib)) then
        do j=1,ns
          if(mib>r(ds(j))*xc) cycle
          ne=ne+1; ds(ne)=ds(j); de(ne)=de(j); dm(ne)=max(dm(j),mib)
        end do
      end if
      ns=ne
      if(sd(i)) then
        last=extend_region(sd,up,i,min_samples)
        ns=ns+1; ds(ns)=i; de(ns)=last; dm(ns)=0
        index=last+1; mib=r(index)
      else
        first=i; last=extend_region(su,down,i,min_samples)
        index=last+1; mib=r(index); begin_block=nc+1
        do j=1,ns
          cs=ds(j); ce=last
          if(r(ce+1)*xc<dm(j)) cycle
          dmax=r(ds(j))
          if(dmax*xc>=r(ce+1)) then
            do while(cs<de(j))
              if(r(cs+1)<=r(ce+1)) exit
              cs=cs+1
            end do
          else if(r(ce+1)*xc>=dmax) then
            do while(ce>first)
              if(r(ce-1)<=dmax) exit
              ce=ce-1
            end do
          end if
          valid=.true.
          if(correction) then
            valid=.false.
            do while(cs<ce)
              if(r(cs)>r(ce)) then
                valid=.true.; exit
              end if
              if(any(pred(ce)==ordering(cs:ce-1))) then
                valid=.true.; exit
              end if
              ce=ce-1
            end do
          end if
          if(.not.valid) cycle
          if(ce-cs+1<csize .or. cs>de(j) .or. ce<first) cycle
          if(nc==size(buffer,1)) then
            allocate(grown(2*size(buffer,1),2)); grown(:nc,:)=buffer
            call move_alloc(grown,buffer)
          end if
          nc=nc+1; buffer(nc,:)=[cs,ce]
        end do
        a=begin_block; b=nc
        do while(a<b)
          tmp=buffer(a,:); buffer(a,:)=buffer(b,:); buffer(b,:)=tmp; a=a+1; b=b-1
        end do
      end if
    end do
    clusters=buffer(:nc,:)
    allocate(ordered_labels(n),labels(n)); ordered_labels=-1; label=0
    do k=1,nc
      cs=clusters(k,1); ce=clusters(k,2)
      if(any(ordered_labels(cs:ce)/=-1)) cycle
      ordered_labels(cs:ce)=label; label=label+1
    end do
    labels(ordering)=ordered_labels
    call ieee_set_status(status)
  end subroutine
end module
