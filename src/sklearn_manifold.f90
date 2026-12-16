! Isomap: sklearn 1.6.1 manifold/_isomap.py and utils/graph.py (BSD).
! Native dense/CSR precomputed neighborhoods and FW/Dijkstra geodesics.
module sklearn_manifold
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use sklearn_common
  use sklearn_sparse, only: csr_matrix,csr_from_dense
  use sklearn_feature_extraction, only: feature_string
  use sklearn_ieee_math, only: ieee_difference
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_positive_inf,ieee_quiet_nan
  use sklearn_tsne, only: tsne,trustworthiness
  use sklearn_model_distances, only: pairwise_distances
  use sklearn_pairwise_distances,only:sparse_distances=>pairwise_distances
  use sklearn_neighbor_sparse_query,only:sparse_training_kneighbors,sparse_kneighbors,sparse_radius_graph
  use sklearn_neighbors,only:nearest_neighbors,neighbor_metric_parameters
  use sklearn_neighbor_query,only:neighbor_query_state
  use sklearn_distance_metrics,only:get_metric,distance_metric
  use sklearn_kernel_pca, only: kernel_pca
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_spectral, only: spectral_embedding
  use sklearn_mds, only: mds
  use sklearn_smacof,only:smacof,smacof_result
  use sklearn_locally_linear, only: locally_linear_embedding,lle_result
  implicit none
  private
  public :: smacof,smacof_result,lle_result,neighbor_metric_parameters
  public :: isomap,spectral_embedding,mds,locally_linear_embedding,tsne,trustworthiness
  abstract interface
    function isomap_distance_callback(a,b)result(value)
      import dp
      real(dp),intent(in)::a(:),b(:)
      real(dp)::value
    end function
  end interface
  type :: isomap
    integer :: n_neighbors=5,n_components=2,n_connected_components_=0
    character(16) :: metric='minkowski'
    character(16)::neighbors_algorithm='auto',neighbors_method_='auto'
    type(nearest_neighbors),private::neighbors_
    logical,private::use_neighbors_fit_=.false.
    type(neighbor_metric_parameters)::metric_params
    type(neighbor_metric_parameters),private::metric_params_fit_
    type(distance_metric),allocatable,private::parameter_metric_fit_
    real(dp) :: p=2
    real(dp), allocatable :: x_fit_(:,:),dist_matrix_(:,:),embedding_(:,:)
    type(kernel_pca) :: kernel_pca_
    type(csr_matrix),allocatable,private::x_sparse_fit_
    real(dp) :: radius=-1
    character(8) :: path_method='auto'
    integer :: n_features_in_=0,n_samples_fit_=0,n_features_out_=0
    character(8) :: path_method_='auto'
    integer, private :: neighbors_fit_=0
    real(dp), private :: radius_fit_=-1,p_fit_=2
    character(16), private :: metric_fit_='minkowski'
    character(16)::eigen_solver='auto'
    real(dp)::tol=0
    integer::max_iter=0
    procedure(isomap_distance_callback),pointer,nopass::metric_function=>null()
    procedure(isomap_distance_callback),pointer,nopass,private::metric_function_fit_=>null()
    logical,private::callback_tree_fit_=.false.
  contains
    procedure, private :: fit_dense=>isomap_fit,fit_sparse=>isomap_fit_sparse
    procedure,private::fit_csc
    generic :: fit=>fit_dense,fit_sparse,fit_csc
    procedure, private :: fit_transform_dense=>isomap_fit_transform,fit_transform_sparse=>isomap_map_sparse
    procedure,private::fit_transform_csc
    generic :: fit_transform=>fit_transform_dense,fit_transform_sparse,fit_transform_csc
    procedure, private :: transform_dense=>isomap_transform,transform_sparse=>isomap_transform_sparse
    procedure,private::transform_csc
    generic :: transform=>transform_dense,transform_sparse,transform_csc
    procedure :: reconstruction_error=>isomap_error
    procedure :: get_feature_names_out=>isomap_names
  end type
contains
  subroutine parameters(self,n)
    class(isomap), intent(inout) :: self
    integer, intent(in) :: n
    type(nearest_neighbors)::empty_neighbors
    call require(any(self%neighbors_algorithm==[character(16)::'auto','brute','kd_tree','ball_tree']),'invalid Isomap neighbors_algorithm')
    if(.not.associated(self%metric_function))call require(.not.any(self%metric==[character(16)::'p','infinity']), &
      'unsupported Isomap metric alias')
    if(associated(self%metric_function))then
      call require(self%neighbors_algorithm/='kd_tree','Isomap KDTree does not support callable metrics')
    else if(self%neighbors_algorithm=='kd_tree')then
      call require(any(self%metric==[character(16)::'euclidean','l2','manhattan','cityblock','l1','chebyshev','minkowski']), &
        'Isomap metric is not supported by KDTree')
    else if(self%neighbors_algorithm=='ball_tree')then
      call require(.not.any(self%metric==[character(16)::'precomputed','cosine','sqeuclidean']),'Isomap metric is not supported by BallTree')
    end if
    if(allocated(self%parameter_metric_fit_))deallocate(self%parameter_metric_fit_)
    self%metric_params_fit_=self%metric_params
    call require(.not.(associated(self%metric_function).and.self%metric_params%configured()), &
      'Isomap callback metric_params keyword forwarding is not implemented')
    self%neighbors_=empty_neighbors;self%use_neighbors_fit_=.false.;self%neighbors_method_='brute'
    call require(n>=1,'Isomap requires at least one sample')
    call require(.not.ieee_is_nan(self%radius),'Isomap radius is NaN')
    call require(ieee_is_finite(self%radius),'Isomap radius must be finite')
    call require(self%radius==-1.or.self%radius>=0,'invalid Isomap radius')
    call require(.not.ieee_is_nan(self%p),'Isomap p is NaN')
    call require(ieee_is_finite(self%p),'Isomap p must be finite')
    call require(self%p>=1,'Isomap p must be at least one')
    call require(self%n_neighbors>=0,'Isomap n_neighbors must be nonnegative')
    if(self%n_neighbors>0) then
      call require(self%radius<0,'Isomap requires either n_neighbors or radius, not both')
      call require(self%n_neighbors<n,'Isomap requires 0 < n_neighbors < n_samples')
    else
      call require(self%radius>=0,'Isomap radius must be nonnegative when n_neighbors=0')
    end if
    call require(self%n_components>0,'invalid Isomap n_components')
    call require(any(self%path_method==['auto    ','FW      ','D       ']),'invalid Isomap path_method')
    call require(any(self%eigen_solver==[character(16)::'auto','dense','arpack']),'invalid Isomap eigen_solver')
    call require(ieee_is_finite(self%tol),'Isomap tol must be finite')
    call require(self%tol>=0,'Isomap tol must be nonnegative')
    call require(self%max_iter>=0,'Isomap max_iter must be positive or 0 for default')
    self%neighbors_fit_=self%n_neighbors;self%radius_fit_=self%radius
    self%metric_fit_=self%metric;self%p_fit_=self%p;self%n_samples_fit_=n
    self%metric_function_fit_=>self%metric_function
    if(self%metric_params_fit_%configured().and.self%metric/='precomputed') &
      self%parameter_metric_fit_=self%metric_params_fit_%kernel(self%metric,self%p)
    self%callback_tree_fit_=.false.
  end subroutine
  subroutine check_distances(x,n,training)
    type(csr_matrix), intent(in) :: x
    integer, intent(in) :: n
    logical, intent(in) :: training
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols==n,'Isomap precomputed distance shape mismatch')
    if(training) call require(x%n_rows==n,'Isomap precomputed fit distances must be square')
    call require(all(ieee_is_finite(x%data)),'Isomap distances must be finite')
    call require(all(x%data>=0),'Isomap distances must be nonnegative')
  end subroutine
  function selected_graph(self,input,training) result(graph)
    class(isomap), intent(in) :: self
    type(csr_matrix), intent(in) :: input
    logical, intent(in) :: training
    type(csr_matrix) :: graph
    integer, allocatable :: order(:),columns(:)
    real(dp), allocatable :: values(:)
    integer :: i,j,lo,hi,take,remove,slot,used,k
    call check_distances(input,self%n_samples_fit_,training)
    graph%n_rows=input%n_rows;graph%n_cols=input%n_cols
    allocate(graph%indptr(input%n_rows+1),columns(size(input%data)),values(size(input%data)))
    used=0;graph%indptr(1)=1
    do i=1,input%n_rows
      lo=input%indptr(i);hi=input%indptr(i+1)-1
      order=argsort(input%data(lo:hi));remove=0;take=size(order)
      if(self%neighbors_fit_>0) then
        take=self%neighbors_fit_;if(training) take=take+1
        call require(size(order)>=take,'not enough stored neighbors for Isomap')
        if(training) then
          do j=1,take
            if(input%indices(lo+order(j)-1)==i) then
              call require(remove==0,'duplicate selected self entries in Isomap neighbors');remove=j
            end if
          end do
          if(remove==0) remove=1
        end if
      end if
      do j=1,take
        slot=lo+order(j)-1;k=input%indices(slot)
        if(self%neighbors_fit_>0) then
          if(j==remove) cycle
        else
          if(training.and.k==i) cycle
          if(input%data(slot)>self%radius_fit_) cycle
        end if
        used=used+1;columns(used)=k;values(used)=input%data(slot)
      end do
      graph%indptr(i+1)=used+1
    end do
    graph%indices=columns(:used);graph%data=values(:used)
  end function
  subroutine isomap_fit(self,x,random_state)
    class(isomap), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: d(:,:)
    type(csr_matrix) :: input,graph
    character(16)::metric
    real(dp)::power
    call check_x(x);call parameters(self,size(x,1))
    if(allocated(self%parameter_metric_fit_))then
      d=self%parameter_metric_fit_%pairwise(x)
    else if(associated(self%metric_function_fit_))then
      d=sparse_distances(x,metric=self%metric_function_fit_)
    else if(self%metric=='precomputed') then
      call require(size(x,1)==size(x,2),'Isomap precomputed fit distances must be square')
      d=x
    else
      metric=self%metric_fit_;power=self%p_fit_
      if(metric=='l2')metric='euclidean'
      if(metric=='l1')metric='manhattan'
      d=pairwise_distances(x,x,metric,power)
    end if
    call require(all(ieee_is_finite(d)),'Isomap distances must be finite')
    call require(all(d>=0),'Isomap distances must be nonnegative')
    if(self%metric_fit_=='precomputed'.and..not.associated(self%metric_function_fit_))then
      input=csr_from_dense(d,.true.);graph=selected_graph(self,input,.true.)
    else
      call fit_dense_neighbors(self,x);graph=dense_neighbor_graph(self)
    end if
    if(allocated(self%x_sparse_fit_))deallocate(self%x_sparse_fit_)
    self%x_fit_=x;self%n_features_in_=size(x,2)
    call embed(self,graph,d,random_state)
  end subroutine
  subroutine fit_dense_neighbors(self,x)
    class(isomap),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    character(16)::method,effective
    real(dp)::power
    type(neighbor_metric_parameters)::resolved
    logical::kd,ball
    method=self%neighbors_algorithm
    call self%metric_params_fit_%resolve(self%metric_fit_,self%p_fit_,effective,power,resolved)
    if(method=='auto')then
      method='brute'
      if(size(x,2)<=15.and.(self%neighbors_fit_==0.or.self%neighbors_fit_<size(x,1)/2))then
        kd=any(effective==[character(16)::'euclidean','l2','manhattan','cityblock','l1','chebyshev','minkowski'])
        ball=kd.or.any(effective==[character(16)::'seuclidean','mahalanobis','haversine','braycurtis','canberra','hamming', &
          'dice','jaccard','rogerstanimoto','russellrao','sokalmichener','sokalsneath'])
        if(effective=='minkowski'.and.allocated(resolved%w))kd=.false.
        if(associated(self%metric_function_fit_))then
          method='ball_tree'
        else if(kd)then
          method='kd_tree'
        else if(ball)then
          method='ball_tree'
        end if
        if(effective=='minkowski'.and.power<1)method='brute'
      end if
    end if
    self%neighbors_%algorithm=method;self%neighbors_%metric=self%metric_fit_;self%neighbors_%p=self%p_fit_
    self%neighbors_%metric_params=self%metric_params_fit_
    self%neighbors_%n_neighbors=max(1,self%neighbors_fit_)
    if(self%radius_fit_>=0)self%neighbors_%radius=self%radius_fit_
    if(associated(self%metric_function_fit_))self%neighbors_%metric_object=get_metric(self%metric_function_fit_)
    call self%neighbors_%fit(x);self%neighbors_method_=self%neighbors_%fit_method_
    if(self%metric_fit_=='mahalanobis'.and.allocated(self%metric_params_fit_%covariance)) &
      call require(self%neighbors_method_/='brute','brute Isomap Mahalanobis requires VI rather than covariance V')
    self%use_neighbors_fit_=.true.
    self%callback_tree_fit_=associated(self%metric_function_fit_).and.self%neighbors_method_/='brute'
  end subroutine
  function dense_neighbor_graph(self,x)result(graph)
    class(isomap),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    type(csr_matrix)::graph,input
    real(dp),allocatable::d(:,:)
    if(self%neighbors_fit_>0)then
      graph=self%neighbors_%kneighbors_graph_csr(x,mode='distance')
    else if(associated(self%metric_function_fit_).and.self%neighbors_method_=='brute')then
      ! Source callable radius dispatch uses pairwise callables; a public
      ! DistanceMetric object has a separate, deliberately restricted contract.
      if(present(x))then
        d=sparse_distances(x,self%neighbors_%x_,metric=self%metric_function_fit_)
      else
        d=sparse_distances(self%neighbors_%x_,metric=self%metric_function_fit_)
      end if
      input=csr_from_dense(d,.true.);graph=selected_graph(self,input,.not.present(x))
    else
      graph=self%neighbors_%radius_neighbors_graph(x,mode='distance')
    end if
  end function
  subroutine isomap_fit_sparse(self,x,random_state)
    class(isomap), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix) :: graph,input
    integer,allocatable::ids(:,:)
    real(dp),allocatable::d(:,:),neighbor_distances(:,:)
    call x%validate();call require(x%n_cols>0,'Isomap requires at least one feature')
    call parameters(self,x%n_rows)
    if(allocated(self%x_fit_))deallocate(self%x_fit_)
    if(allocated(self%x_sparse_fit_))deallocate(self%x_sparse_fit_)
    self%n_features_in_=x%n_cols
    if(allocated(self%parameter_metric_fit_))then
      self%neighbors_%algorithm=self%neighbors_algorithm;self%neighbors_%metric=self%metric_fit_;self%neighbors_%p=self%p_fit_
      self%neighbors_%metric_params=self%metric_params_fit_;self%neighbors_%n_neighbors=max(1,self%neighbors_fit_)
      if(self%radius_fit_>=0)self%neighbors_%radius=self%radius_fit_
      call self%neighbors_%fit(x)
      self%neighbors_method_=self%neighbors_%fit_method_;self%use_neighbors_fit_=.true.
      d=self%parameter_metric_fit_%pairwise(x)
      call require(all(ieee_is_finite(d)).and.all(d>=0),'Isomap parameterized distances must be finite and nonnegative')
      graph=dense_neighbor_graph(self)
      self%x_sparse_fit_=x;call embed(self,graph,d,random_state)
    else if(associated(self%metric_function_fit_))then
      d=sparse_distances(x,metric=self%metric_function_fit_)
      input=csr_from_dense(d,.true.);graph=selected_graph(self,input,.true.)
      self%x_sparse_fit_=x;call embed(self,graph,d,random_state)
    else if(self%metric_fit_=='precomputed')then
      call require(x%n_rows==x%n_cols,'Isomap precomputed fit distances must be square')
      graph=selected_graph(self,x,.true.)
      call embed(self,graph,random_state=random_state)
    else
      d=sparse_distances(x,metric=sparse_metric(self))
      self%x_sparse_fit_=x
      if(self%neighbors_fit_>0)then
        call sparse_training_kneighbors(self%x_sparse_fit_,neighbor_distances,ids,self%neighbors_fit_, &
          sparse_metric(self),.false.,self%p_fit_)
        graph=feature_neighbors(neighbor_distances,ids,self%n_samples_fit_)
      else
        graph=sparse_radius_graph(self%x_sparse_fit_,radius=self%radius_fit_,metric=sparse_metric(self), &
          sort_results=.false.,power=self%p_fit_,include_self=.false.)
      end if
      call embed(self,graph,d,random_state)
    end if
  end subroutine
  function sparse_metric(self)result(metric)
    class(isomap),intent(in)::self
    character(16)::metric
    real(dp)::power
    type(neighbor_metric_parameters)::resolved
    metric=self%metric_fit_;power=self%p_fit_
    if(allocated(self%parameter_metric_fit_)) &
      call self%metric_params_fit_%resolve(self%metric_fit_,self%p_fit_,metric,power,resolved)
    if(metric=='minkowski')then
      if(allocated(self%parameter_metric_fit_))call require(.not.allocated(self%metric_params_fit_%w), &
        'sparse Isomap weighted Minkowski metric is not supported')
      if(power==1)metric='manhattan'
      if(power==2)metric='euclidean'
    end if
    call require(any(metric==[character(16)::'euclidean','l2','manhattan','cityblock','l1','cosine']), &
      'Isomap metric is not valid for sparse feature input')
  end function
  subroutine embed(self,neighbors,full_distances,random_state)
    class(isomap), intent(inout) :: self
    type(csr_matrix), intent(in) :: neighbors
    real(dp), intent(in), optional :: full_distances(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: graph(:,:),g(:,:)
    integer, allocatable :: components(:),queue(:)
    real(dp) :: infinity,best
    integer :: n,i,j,t,c,head,tail,a,b,left,right
    n=neighbors%n_rows;infinity=ieee_value(0._dp,ieee_positive_inf)
    allocate(graph(n,n),components(n),queue(n));graph=infinity;components=0
    do i=1,n
      do t=neighbors%indptr(i),neighbors%indptr(i+1)-1
        j=neighbors%indices(t);graph(i,j)=min(graph(i,j),neighbors%data(t))
        graph(j,i)=min(graph(j,i),neighbors%data(t))
      end do
      graph(i,i)=0
    end do
    c=0
    do i=1,n
      if(components(i)/=0) cycle
      c=c+1;head=1;tail=1;queue(1)=i;components(i)=c
      do while(head<=tail)
        do j=1,n
          if(components(j)/=0) cycle
          if(.not.ieee_is_finite(graph(queue(head),j))) cycle
          tail=tail+1;queue(tail)=j;components(j)=c
        end do
        head=head+1
      end do
    end do
    self%n_connected_components_=c
    if(c>1) then
      call require(present(full_distances),'disconnected precomputed CSR Isomap graph cannot be completed')
      if(self%metric_fit_=='mahalanobis')call require(.not.allocated(self%metric_params_fit_%covariance), &
        'disconnected Isomap Mahalanobis completion requires VI rather than covariance V')
      do a=2,c
        do b=1,a-1
          best=infinity;left=0;right=0
          do i=1,n
            if(components(i)/=a) cycle
            do j=1,n
              if(components(j)/=b) cycle
              if(full_distances(i,j)<best) then
                best=full_distances(i,j);left=i;right=j
              end if
            end do
          end do
          call require(left>0,'Isomap component distance is not finite')
          graph(left,right)=best;graph(right,left)=best
        end do
      end do
    end if
    self%path_method_=self%path_method
    if(self%path_method_=='auto') then
      self%path_method_='D'
      if(n<100.or.count(ieee_is_finite(graph))>=real(n,dp)*n/4) self%path_method_='FW'
    end if
    if(self%path_method_=='FW') then
      call floyd_warshall(graph);self%dist_matrix_=graph
    else
      self%dist_matrix_=dijkstra_all(graph)
    end if
    call require(all(ieee_is_finite(self%dist_matrix_)),'Isomap geodesics exceed finite working range')
    call require(maxval(self%dist_matrix_)<=sqrt(huge(1._dp))/4,'Isomap geodesics exceed kernel working range')
    self%kernel_pca_=kernel_pca();self%kernel_pca_%kernel='precomputed'
    self%kernel_pca_%n_components=self%n_components
    self%kernel_pca_%eigen_solver=self%eigen_solver;self%kernel_pca_%tol=self%tol
    self%kernel_pca_%max_iter=self%max_iter
    g=-0.5_dp*self%dist_matrix_**2;self%embedding_=self%kernel_pca_%fit_transform(g,random_state)
    self%n_features_out_=size(self%embedding_,2)
  end subroutine
  subroutine floyd_warshall(d)
    real(dp), intent(inout) :: d(:,:)
    integer :: i,j,k
    do k=1,size(d,1)
      do j=1,size(d,1)
        if(.not.ieee_is_finite(d(k,j))) cycle
        do i=1,size(d,1)
          if(.not.ieee_is_finite(d(i,k))) cycle
          d(i,j)=min(d(i,j),ieee_difference(d(i,k),-d(k,j)))
        end do
      end do
    end do
  end subroutine
  function dijkstra_all(graph) result(distances)
    real(dp), intent(in) :: graph(:,:)
    real(dp), allocatable :: distances(:,:),keys(:),values(:)
    integer, allocatable :: pointers(:),columns(:),heap(:),position(:)
    integer :: n,i,j,t,used,source,active,at,parent,child,node,neighbor,swap
    real(dp) :: candidate
    n=size(graph,1);allocate(distances(n,n),keys(n),pointers(n+1),heap(n),position(n))
    allocate(columns(count(ieee_is_finite(graph))),values(count(ieee_is_finite(graph))))
    used=0;pointers(1)=1
    do i=1,n
      do j=1,n
        if(.not.ieee_is_finite(graph(i,j)).or.i==j) cycle
        used=used+1;columns(used)=j;values(used)=graph(i,j)
      end do
      pointers(i+1)=used+1
    end do
    do source=1,n
      keys=ieee_value(0._dp,ieee_positive_inf);position=0;keys(source)=0
      active=1;heap(1)=source;position(source)=1
      do while(active>0)
        node=heap(1);position(node)=-1
        heap(1)=heap(active);active=active-1
        if(active>0) then
          position(heap(1))=1;at=1
          do while(2*at<=active)
            child=2*at
            if(child<active) then
              if(keys(heap(child+1))<keys(heap(child))) child=child+1
            end if
            if(keys(heap(at))<=keys(heap(child))) exit
            swap=heap(at);heap(at)=heap(child);heap(child)=swap
            position(heap(at))=at;position(heap(child))=child;at=child
          end do
        end if
        do t=pointers(node),pointers(node+1)-1
          neighbor=columns(t)
          if(position(neighbor)<0) cycle
          candidate=ieee_difference(keys(node),-values(t))
          if(candidate>=keys(neighbor)) cycle
          keys(neighbor)=candidate;at=position(neighbor)
          if(at==0) then
            active=active+1;at=active;heap(at)=neighbor;position(neighbor)=at
          end if
          do while(at>1)
            parent=at/2
            if(keys(heap(parent))<=keys(heap(at))) exit
            swap=heap(parent);heap(parent)=heap(at);heap(at)=swap
            position(heap(parent))=parent;position(heap(at))=at;at=parent
          end do
        end do
      end do
      distances(source,:)=keys
    end do
  end function
  function isomap_fit_transform(self,x,random_state) result(z)
    class(isomap), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: z(:,:)
    call self%fit(x,random_state);z=self%embedding_
  end function
  function isomap_map_sparse(self,x,random_state) result(z)
    class(isomap), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: z(:,:)
    call self%fit(x,random_state);z=self%embedding_
  end function
  function isomap_transform(self,x) result(z)
    class(isomap), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:),d(:,:)
    type(csr_matrix) :: input
    call require(allocated(self%embedding_),'Isomap is not fitted');call check_x(x)
    call require(size(x,2)==self%n_features_in_,'Isomap query feature count mismatch')
    if(self%use_neighbors_fit_)then
      input=dense_neighbor_graph(self,x);z=project(self,input,.true.);return
    end if
    if(associated(self%metric_function_fit_))then
      if(allocated(self%x_sparse_fit_))then
        d=sparse_distances(x,self%x_sparse_fit_,metric=self%metric_function_fit_)
      else
        d=sparse_distances(x,self%x_fit_,metric=self%metric_function_fit_)
      end if
    else if(self%metric_fit_=='precomputed') then
      d=x
    else if(allocated(self%x_sparse_fit_))then
      input=feature_query_dense(self,x);z=project(self,input,.true.);return
    else
      d=pairwise_distances(x,self%x_fit_,self%metric_fit_,self%p_fit_)
    end if
    input=csr_from_dense(d,.true.);z=project(self,input)
  end function
  function isomap_transform_sparse(self,x) result(z)
    class(isomap), intent(in) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), allocatable :: z(:,:),d(:,:)
    type(csr_matrix)::input
    type(neighbor_query_state)::working
    integer,allocatable::indices(:,:)
    call require(allocated(self%embedding_),'Isomap is not fitted')
    call x%validate()
    call require(x%n_cols==self%n_features_in_,'Isomap query feature count mismatch')
    if(self%use_neighbors_fit_.and..not.associated(self%metric_function_fit_)) &
      call require(self%neighbors_method_=='brute','Isomap tree fit requires dense queries')
    if(allocated(self%parameter_metric_fit_))then
      if(allocated(self%x_sparse_fit_))then
        input=feature_query_sparse(self,x)
      else
        call require(self%metric_fit_/='mahalanobis','Isomap Mahalanobis does not support CSR queries')
        call working%fit(self%x_fit_,self%metric_fit_,self%p_fit_,'brute',30,max(1,self%neighbors_fit_), &
          metric_object=self%parameter_metric_fit_)
        if(self%neighbors_fit_>0)then
          call working%kneighbors_csr(self%x_fit_,x,d,indices,self%neighbors_fit_)
          input=feature_neighbors(d,indices,self%n_samples_fit_)
        else
          ! Named-parameter radius dispatch uses this internal reduction
          ! kernel; the public DistanceMetric-object radius API stays restricted.
          call working%classmode_kernel()
          input=working%radius_graph_csr(self%x_fit_,x,self%radius_fit_,.false.)
        end if
      end if
      z=project(self,input,.true.);return
    end if
    if(associated(self%metric_function_fit_))then
      call require(.not.self%callback_tree_fit_,'Isomap callback tree fit requires dense queries')
      if(allocated(self%x_sparse_fit_))then
        d=sparse_distances(x,self%x_sparse_fit_,metric=self%metric_function_fit_)
      else
        d=sparse_distances(x,self%x_fit_,metric=self%metric_function_fit_)
      end if
      input=csr_from_dense(d,.true.);z=project(self,input)
    else if(self%metric_fit_=='precomputed')then
      z=project(self,x)
    else
      input=feature_query_sparse(self,x);z=project(self,input,.true.)
    end if
  end function
  function feature_neighbors(distances,indices,n)result(graph)
    real(dp),intent(in)::distances(:,:)
    integer,intent(in)::indices(:,:),n
    type(csr_matrix)::graph
    integer::m,k,i
    m=size(indices,1);k=size(indices,2)
    call require(int(m,8)*k<huge(1),'Isomap neighbor graph exceeds integer capacity')
    graph%n_rows=m;graph%n_cols=n;graph%indptr=[(1+i*k,i=0,m)]
    graph%indices=reshape(transpose(indices),[m*k]);graph%data=reshape(transpose(distances),[m*k])
  end function
  function feature_query_dense(self,x)result(graph)
    class(isomap),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(csr_matrix)::graph
    integer,allocatable::ids(:,:)
    real(dp),allocatable::d(:,:)
    if(self%neighbors_fit_>0)then
      call sparse_kneighbors(self%x_sparse_fit_,x,d,ids,self%neighbors_fit_,sparse_metric(self),self%p_fit_)
      graph=feature_neighbors(d,ids,self%n_samples_fit_)
    else
      graph=sparse_radius_graph(self%x_sparse_fit_,x,self%radius_fit_,sparse_metric(self),.false.,self%p_fit_)
    end if
  end function
  function feature_query_sparse(self,x)result(graph)
    class(isomap),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::graph,training
    integer,allocatable::ids(:,:)
    real(dp),allocatable::d(:,:)
    if(allocated(self%x_sparse_fit_))then
      training=self%x_sparse_fit_
      if(self%neighbors_fit_>0)then
        call sparse_kneighbors(training,x,d,ids,self%neighbors_fit_,sparse_metric(self),self%p_fit_)
      else
        graph=sparse_radius_graph(training,x,self%radius_fit_,sparse_metric(self),.false.,self%p_fit_)
      end if
    else
      if(self%neighbors_fit_>0)then
        call sparse_kneighbors(self%x_fit_,x,d,ids,self%neighbors_fit_,sparse_metric(self),self%p_fit_)
      else
        graph=sparse_radius_graph(self%x_fit_,x,self%radius_fit_,sparse_metric(self),.false.,self%p_fit_)
      end if
    end if
    if(self%neighbors_fit_>0)graph=feature_neighbors(d,ids,self%n_samples_fit_)
  end function
  function project(self,input,selected) result(z)
    class(isomap), intent(in) :: self
    type(csr_matrix), intent(in) :: input
    logical,optional,intent(in)::selected
    real(dp), allocatable :: z(:,:),geodesic(:,:)
    type(csr_matrix) :: neighbors
    real(dp) :: candidate
    integer :: i,j,t,k
    if(present(selected))then
      if(selected)then
        neighbors=input
      else
        neighbors=selected_graph(self,input,.false.)
      end if
    else
      neighbors=selected_graph(self,input,.false.)
    end if
    allocate(geodesic(input%n_rows,self%n_samples_fit_));geodesic=ieee_value(0._dp,ieee_positive_inf)
    do i=1,input%n_rows
      call require(neighbors%indptr(i+1)>neighbors%indptr(i),'Isomap query has no neighbors within radius')
      do t=neighbors%indptr(i),neighbors%indptr(i+1)-1
        k=neighbors%indices(t)
        do j=1,self%n_samples_fit_
          candidate=ieee_difference(neighbors%data(t),-self%dist_matrix_(k,j))
          geodesic(i,j)=min(geodesic(i,j),candidate)
        end do
      end do
    end do
    call require(all(ieee_is_finite(geodesic)),'Isomap query geodesics exceed finite working range')
    call require(maxval(geodesic)<=sqrt(huge(1._dp))/4,'Isomap query geodesics exceed kernel working range')
    z=self%kernel_pca_%transform(-0.5_dp*geodesic**2)
  end function
  function isomap_names(self,input_features) result(names)
    class(isomap), intent(in) :: self
    character(*), intent(in), optional :: input_features(:)
    type(feature_string), allocatable :: names(:)
    character(32) :: suffix
    integer :: i
    call require(allocated(self%embedding_),'Isomap is not fitted')
    if(present(input_features)) call require(size(input_features)==self%n_features_in_,'Isomap input feature name count mismatch')
    allocate(names(self%n_features_out_))
    do i=1,size(names)
      write(suffix,'(i0)') i-1;names(i)%text='isomap'//trim(suffix)
    end do
  end function
  real(dp) function isomap_error(self) result(error)
    class(isomap), intent(in) :: self
    real(dp), allocatable :: g(:,:),means(:)
    real(dp)::radicand
    integer :: n
    call require(allocated(self%dist_matrix_),'Isomap is not fitted')
    n=size(self%dist_matrix_,1); g=-0.5_dp*self%dist_matrix_**2; means=sum(g,dim=1)/n
    g=g-spread(means,1,n)-spread(means,2,n)+sum(means)/n
    radicand=sum(g*g)-sum(self%kernel_pca_%eigenvalues_**2)
    if(radicand<0)then
      error=ieee_value(0._dp,ieee_quiet_nan)
    else
      error=sqrt(radicand)/n
    endif
  end function
  subroutine fit_csc(self,x,random_state)
    class(isomap),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    call self%fit(csr_from_csc(x),random_state)
  end subroutine
  function transform_csc(self,x)result(z)
    class(isomap),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::z(:,:)
    z=self%transform(csr_from_csc(x))
  end function
  function fit_transform_csc(self,x,random_state)result(z)
    class(isomap),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),allocatable::z(:,:)
    z=self%fit_transform(csr_from_csc(x),random_state)
  end function
end module
