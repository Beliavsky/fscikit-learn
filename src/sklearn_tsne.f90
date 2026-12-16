! Exact/Barnes-Hut t-SNE and trustworthiness: sklearn 1.6.1 manifold/_t_sne.py.
! BSD-3-Clause adaptation; see THIRD_PARTY_NOTICES.md and LICENSES/.
module sklearn_tsne
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use sklearn_common, only: dp,require,check_x,argsort
  use sklearn_trustworthiness,only:trustworthiness
  use sklearn_model_distances, only: pairwise_distances
  use sklearn_pairwise_distances,only:sparse_distances=>pairwise_distances
  use sklearn_pairwise_chunks,only:pairwise_distances_chunked,pairwise_distance_iterator,distance_chunk
  use sklearn_neighbor_selection,only:pairwise_knn_order
  use sklearn_neighbors,only:nearest_neighbors,neighbor_metric_parameters
  use sklearn_distance_metrics,only:get_metric
  use sklearn_legacy_rng, only: legacy_random_state
  use sklearn_feature_extraction,only:feature_string
  use sklearn_sparse, only: csr_matrix,csr_from_dense
  use sklearn_tsne_bh, only: tsne_bh_probabilities
  use sklearn_randomized_svd_core, only: randomized_svd
  use sklearn_tsne_core, only: tsne_joint_probabilities,tsne_exact_objective,tsne_gradient_descent,tsne_sum32
  use, intrinsic :: iso_fortran_env, only: real32,int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: tsne,trustworthiness
  abstract interface
    function tsne_distance_callback(a,b)result(value)
      import dp
      real(dp),intent(in)::a(:),b(:)
      real(dp)::value
    end function
  end interface
  type :: tsne
    integer :: n_components=2,max_iter=1000,n_iter_without_progress=300,random_state=0
    integer :: n_iter_=0,n_features_in_=0
    real(dp) :: perplexity=30,early_exaggeration=12,learning_rate=-1,min_grad_norm=1.e-7_dp,p=2
    real(dp) :: kl_divergence_=0,learning_rate_=0
    character(32) :: metric='euclidean'
    character(16) :: method='barnes_hut',init='pca'
    real(dp), allocatable :: embedding_(:,:)
    real(dp),allocatable::init_embedding(:,:)
    type(neighbor_metric_parameters)::metric_params
    real(dp) :: angle=.5_dp
    procedure(tsne_distance_callback),pointer,nopass::metric_function=>null()
  contains
    procedure, private :: fit_dense=>tsne_fit,fit_sparse=>tsne_fit_sparse
    procedure,private::fit_csc
    generic :: fit=>fit_dense,fit_sparse,fit_csc
    procedure, private :: map_dense=>tsne_fit_transform,map_sparse=>tsne_map_sparse
    procedure,private::map_csc
    generic :: fit_transform=>map_dense,map_sparse,map_csc
    procedure::get_feature_names_out=>tsne_names
  end type
contains
  function tsne_names(self,input_features)result(names)
    class(tsne),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    type(feature_string),allocatable::names(:)
    character(32)::suffix
    integer::i
    call require(allocated(self%embedding_),'t-SNE is not fitted')
    if(present(input_features))call require(size(input_features)==self%n_features_in_,'t-SNE input feature name count mismatch')
    allocate(names(size(self%embedding_,2)))
    do i=1,size(names)
      write(suffix,'(i0)')i-1;names(i)%text='tsne'//trim(suffix)
    end do
  end function
  function input_distances(x,metric,p) result(distances)
    real(dp), intent(in) :: x(:,:),p
    character(*), intent(in) :: metric
    real(dp), allocatable :: distances(:,:)
    call check_x(x)
    if(metric=='precomputed') then
      call require(size(x,1)==size(x,2),'manifold precomputed distances must be square')
      call require(all(x>=0),'manifold precomputed distances must be nonnegative')
      distances=x
    else
      distances=pairwise_distances(x,x,metric,p)
    end if
  end function
  subroutine parameters(self,n,borrowed)
    class(tsne), intent(in) :: self
    integer, intent(in) :: n
    integer :: k
    logical,intent(in)::borrowed
    k=self%n_components
    call require(n>=2,'t-SNE requires at least two samples')
    call require(.not.(associated(self%metric_function).and.self%metric_params%configured()), &
      't-SNE callback metric_params keyword forwarding is not implemented')
    if(.not.borrowed)call require(self%random_state>=0,'t-SNE random_state must be nonnegative')
    call require(k>0,'t-SNE n_components must be positive')
    call require(self%method=='exact'.or.self%method=='barnes_hut','invalid t-SNE method')
    if(self%method=='barnes_hut') call require(k<=3,'Barnes-Hut t-SNE requires one to three components')
    call require(self%max_iter>=250,'t-SNE max_iter must be at least 250')
    call require(self%n_iter_without_progress>0,'t-SNE progress patience must be positive')
    call require(ieee_is_finite(self%early_exaggeration),'t-SNE early exaggeration must be finite')
    call require(self%early_exaggeration>=1,'t-SNE early exaggeration must be at least one')
    call require(ieee_is_finite(self%learning_rate),'t-SNE learning rate must be finite')
    call require(self%learning_rate==-1.or.self%learning_rate>0,'invalid t-SNE learning rate')
    call require(ieee_is_finite(self%min_grad_norm),'t-SNE gradient threshold must be finite')
    call require(self%min_grad_norm>=0,'t-SNE gradient threshold must be nonnegative')
    call require(ieee_is_finite(self%perplexity),'t-SNE perplexity must be finite')
    call require(self%perplexity>0.and.self%perplexity<n,'t-SNE requires 0 < perplexity < n_samples')
    call require(real(self%perplexity,real32)>0,'t-SNE perplexity is below float32 range')
    call require(ieee_is_finite(self%angle),'t-SNE angle must be finite')
    call require(self%angle>=0.and.self%angle<=1,'t-SNE angle must be in [0,1]')
  end subroutine
  subroutine tsne_fit(self,x,init,random_state)
    class(tsne), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(in), optional :: init(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: distances(:,:),probabilities(:),position(:,:)
    type(csr_matrix) :: graph,p
    type(nearest_neighbors)::neighbors
    logical :: single
    integer :: n
    call check_x(x);n=size(x,1);call parameters(self,n,present(random_state))
    if(self%metric_params%configured().and.self%metric/='precomputed')then
      if(self%method=='exact')then
        distances=parameter_distances_dense(self,x)
        call tsne_joint_probabilities(distances,self%perplexity,probabilities)
      else
        neighbors%n_neighbors=tsne_neighbor_count(self,n);neighbors%metric=self%metric;neighbors%p=self%p
        neighbors%metric_params=self%metric_params
        call neighbors%fit(x);graph=neighbors%kneighbors_graph_csr(mode='distance')
        call square_parameter_graph(graph)
        call tsne_bh_probabilities(graph,self%perplexity,p);allocate(probabilities(0))
      end if
    else if(associated(self%metric_function))then
      if(self%method=='exact')then
        distances=sparse_distances(x,metric=self%metric_function)
        call require(all(ieee_is_finite(distances)),'t-SNE callback distances must be finite')
        call require(all(distances>=0),'t-SNE callback distances must be nonnegative')
        call require(maxval(distances)<=sqrt(real(huge(1._real32),dp)),'t-SNE distances exceed float32 range')
        distances=distances**2
        call tsne_joint_probabilities(distances,self%perplexity,probabilities)
      else
        neighbors%n_neighbors=tsne_neighbor_count(self,size(x,1))
        neighbors%algorithm='brute'
        if(size(x,2)<=15.and.neighbors%n_neighbors<n/2)neighbors%algorithm='ball_tree'
        neighbors%metric_object=get_metric(self%metric_function)
        call neighbors%fit(x);graph=neighbors%kneighbors_graph_csr(mode='distance')
        call require(all(ieee_is_finite(graph%data)),'t-SNE callback distances must be finite')
        call require(maxval(abs(graph%data))<=sqrt(real(huge(1._real32),dp)),'t-SNE distances exceed float32 range')
        graph%data=graph%data**2
        call tsne_bh_probabilities(graph,self%perplexity,p);allocate(probabilities(0))
      end if
    else if(self%method=='exact') then
      if(self%metric=='euclidean') then
        distances=pairwise_distances(x,x,'sqeuclidean')
      else
        distances=input_distances(x,self%metric,self%p)
        call require(maxval(distances)<=sqrt(real(huge(1._real32),dp)),'t-SNE distances exceed float32 range')
        distances=distances**2
      end if
      call tsne_joint_probabilities(distances,self%perplexity,probabilities)
    else
      distances=input_distances(x,self%metric,self%p)
      graph=nearest_graph(self,csr_from_dense(distances,.true.))
      call tsne_bh_probabilities(graph,self%perplexity,p);allocate(probabilities(0))
    end if
    call initialize(self,n,position,single,init,x,random_state)
    call optimize(self,position,probabilities,single,p)
    self%n_features_in_=size(x,2)
  end subroutine
  subroutine tsne_fit_sparse(self,x,init,random_state)
    class(tsne), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), intent(in), optional :: init(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    type(csr_matrix) :: graph,p
    real(dp), allocatable :: position(:,:),probabilities(:),distances(:,:)
    type(nearest_neighbors)::neighbors
    character(32) :: metric
    logical :: single
    call x%validate();call parameters(self,x%n_rows,present(random_state))
    if(self%metric_params%configured().and.self%metric/='precomputed')then
      if(self%method=='exact')then
        distances=parameter_distances_sparse(self,x)
        call tsne_joint_probabilities(distances,self%perplexity,probabilities)
      else
        neighbors%n_neighbors=tsne_neighbor_count(self,x%n_rows);neighbors%metric=self%metric;neighbors%p=self%p
        neighbors%metric_params=self%metric_params
        call neighbors%fit(x);graph=neighbors%kneighbors_graph_csr(mode='distance')
        call square_parameter_graph(graph)
        call tsne_bh_probabilities(graph,self%perplexity,p);allocate(probabilities(0))
      end if
    else if(associated(self%metric_function))then
      if(self%method=='exact')then
        distances=sparse_distances(x,metric=self%metric_function)
        call require(all(ieee_is_finite(distances)),'t-SNE callback distances must be finite')
        call require(all(distances>=0),'t-SNE callback distances must be nonnegative')
        call require(maxval(distances)<=sqrt(real(huge(1._real32),dp)),'t-SNE distances exceed float32 range')
        distances=distances**2
        call tsne_joint_probabilities(distances,self%perplexity,probabilities)
      else
        graph=callback_sparse_graph(self,x)
        call require(all(ieee_is_finite(graph%data)),'t-SNE callback distances must be finite')
        call require(maxval(abs(graph%data))<=sqrt(real(huge(1._real32),dp)),'t-SNE distances exceed float32 range')
        graph%data=graph%data**2
        call tsne_bh_probabilities(graph,self%perplexity,p);allocate(probabilities(0))
      end if
    else if(self%metric=='precomputed')then
      call require(self%method=='barnes_hut','CSR precomputed t-SNE requires method=barnes_hut')
      call require(x%n_rows==x%n_cols,'manifold precomputed distances must be square')
      graph=nearest_graph(self,x);call tsne_bh_probabilities(graph,self%perplexity,p)
      allocate(probabilities(0))
    else
      metric=self%metric
      ! NearestNeighbors reduces unweighted Minkowski p=1/2 before sparse dispatch.
      if(metric=='minkowski'.and.self%method=='barnes_hut')then
        call require(self%p==1.or.self%p==2,'CSR t-SNE Minkowski requires p=1 or p=2')
        metric='euclidean';if(self%p==1)metric='manhattan'
      end if
      if(self%method=='exact')then
        if(metric=='euclidean'.or.metric=='l2')then
          distances=sparse_distances(x,metric=metric,squared=.true.)
        else
          distances=sparse_distances(x,metric=metric)
          call require(maxval(distances)<=sqrt(real(huge(1._real32),dp)),'t-SNE distances exceed float32 range')
          distances=distances**2
        end if
        call tsne_joint_probabilities(distances,self%perplexity,probabilities)
      else
        distances=sparse_distances(x,metric=metric)
        graph=nearest_graph(self,csr_from_dense(distances,.true.))
        call tsne_bh_probabilities(graph,self%perplexity,p);allocate(probabilities(0))
      end if
    end if
    call initialize(self,x%n_rows,position,single,init,random_state=random_state)
    call optimize(self,position,probabilities,single,p);self%n_features_in_=x%n_cols
  end subroutine
  subroutine square_parameter_graph(graph)
    type(csr_matrix),intent(inout)::graph
    call require(all(ieee_is_finite(graph%data)).and.all(graph%data>=0),'t-SNE metric parameter distances must be finite and nonnegative')
    call require(maxval(graph%data)<=sqrt(real(huge(1._real32),dp)),'t-SNE distances exceed float32 range')
    graph%data=graph%data**2
  end subroutine
  function parameter_distances_dense(self,x)result(d)
    class(tsne),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::d(:,:)
    real(dp)::power
    call require(.not.allocated(self%metric_params%covariance),'exact t-SNE Mahalanobis requires VI rather than covariance V')
    if(self%metric=='minkowski')then
      power=self%p;if(allocated(self%metric_params%p))power=self%metric_params%p
      d=sparse_distances(x,metric=self%metric,p=power,w=self%metric_params%w,v=self%metric_params%v,vi=self%metric_params%vi)
    else
      d=sparse_distances(x,metric=self%metric,p=self%metric_params%p,w=self%metric_params%w,v=self%metric_params%v,vi=self%metric_params%vi)
    end if
    call square_parameter_distances(d)
  end function
  function parameter_distances_sparse(self,x)result(d)
    class(tsne),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::d(:,:)
    real(dp)::power
    call require(.not.allocated(self%metric_params%covariance),'exact t-SNE Mahalanobis requires VI rather than covariance V')
    if(self%metric=='minkowski')then
      power=self%p;if(allocated(self%metric_params%p))power=self%metric_params%p
      d=sparse_distances(x,metric=self%metric,p=power,w=self%metric_params%w,v=self%metric_params%v,vi=self%metric_params%vi)
    else
      d=sparse_distances(x,metric=self%metric,p=self%metric_params%p,w=self%metric_params%w,v=self%metric_params%v,vi=self%metric_params%vi)
    end if
    call square_parameter_distances(d)
  end function
  subroutine square_parameter_distances(d)
    real(dp),intent(inout)::d(:,:)
    call require(all(ieee_is_finite(d)).and.all(d>=0),'t-SNE metric parameter distances must be finite and nonnegative')
    call require(maxval(d)<=sqrt(real(huge(1._real32),dp)),'t-SNE distances exceed float32 range')
    d=d**2
  end subroutine
  function callback_sparse_graph(self,x)result(graph)
    class(tsne),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::graph
    type(pairwise_distance_iterator)::stream
    type(distance_chunk)::chunk
    integer,allocatable::order(:)
    integer::n,k,row,i,j,remove,used
    n=x%n_rows;k=tsne_neighbor_count(self,n)
    call require(int(n,int64)*k<huge(1),'t-SNE callback graph exceeds integer capacity')
    graph%n_rows=n;graph%n_cols=n
    allocate(graph%indptr(n+1),graph%indices(n*k),graph%data(n*k))
    stream=pairwise_distances_chunked(x,metric=self%metric_function,working_memory=8._dp*n/1048576)
    used=0;graph%indptr(1)=1
    do while(stream%next(chunk))
      do i=1,chunk%distance%n_rows
        row=chunk%distance%start+i
        call require(all(ieee_is_finite(chunk%distance%values(i,:))),'t-SNE callback distances must be finite')
        order=pairwise_knn_order(chunk%distance%values(i,:),k+1)
        remove=0
        do j=1,k+1
          if(order(j)==row)remove=j
        end do
        if(remove==0)remove=1
        do j=1,k+1
          if(j==remove)cycle
          used=used+1;graph%indices(used)=order(j);graph%data(used)=chunk%distance%values(i,order(j))
        end do
        graph%indptr(row+1)=used+1
      end do
    end do
  end function
  integer function tsne_neighbor_count(self,n)result(k)
    class(tsne),intent(in)::self
    integer,intent(in)::n
    k=n-1
    if(self%perplexity<real(n-2,dp)/3)k=int(3*self%perplexity+1)
  end function
  function nearest_graph(self,input) result(graph)
    class(tsne), intent(in) :: self
    type(csr_matrix), intent(in) :: input
    type(csr_matrix) :: graph
    integer, allocatable :: order(:)
    integer :: n,k,i,j,t,lo,hi,remove,used
    integer(int64) :: capacity
    n=input%n_rows;call input%validate()
    call require(input%n_rows==input%n_cols,'manifold precomputed distances must be square')
    call require(all(ieee_is_finite(input%data)),'Barnes-Hut distances must be finite')
    call require(all(input%data>=0),'manifold precomputed distances must be nonnegative')
    k=n-1
    if(self%perplexity<real(n-2,dp)/3) k=int(3*self%perplexity+1)
    capacity=int(n,int64)*k
    call require(capacity<huge(1),'Barnes-Hut graph exceeds integer capacity')
    graph%n_rows=n;graph%n_cols=n;allocate(graph%indptr(n+1),graph%indices(int(capacity)),graph%data(int(capacity)))
    used=0;graph%indptr(1)=1
    do i=1,n
      lo=input%indptr(i);hi=input%indptr(i+1)-1;order=argsort(input%data(lo:hi))
      call require(size(order)>=k+1,'not enough stored neighbors for Barnes-Hut t-SNE')
      remove=0
      do j=1,k+1
        if(input%indices(lo+order(j)-1)==i) then
          call require(remove==0,'duplicate selected self entries in Barnes-Hut neighbors');remove=j
        end if
      end do
      if(remove==0) remove=1
      do j=1,k+1
        if(j==remove) cycle
        t=lo+order(j)-1
        call require(input%data(t)<=sqrt(real(huge(1._real32),dp)),'t-SNE distances exceed float32 range')
        used=used+1;graph%indices(used)=input%indices(t);graph%data(used)=input%data(t)**2
      end do
      graph%indptr(i+1)=used+1
    end do
  end function
  subroutine initialize(self,n,position,single,init,x,random_state)
    class(tsne), intent(in) :: self
    integer, intent(in) :: n
    real(dp), allocatable, intent(out) :: position(:,:)
    logical, intent(out) :: single
    real(dp), optional, intent(in) :: init(:,:),x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    type(legacy_random_state) :: rng
    real(dp), allocatable :: centered(:,:),s(:),u(:,:),vt(:,:)
    real(real32), allocatable :: initial32(:,:)
    real(real32) :: mean32,scale32
    integer :: k,i,j,index
    k=self%n_components
    if(present(random_state))then
      rng=random_state
    else
      call rng%seed(self%random_state)
    end if
    allocate(position(n,k)); single=.not.present(init).and..not.allocated(self%init_embedding)
    if(present(init)) then
      call check_x(init)
      call require(size(init,1)==n.and.size(init,2)==k,'t-SNE initial embedding shape mismatch')
      position=init
    else if(allocated(self%init_embedding))then
      call check_x(self%init_embedding)
      call require(all(shape(self%init_embedding)==[n,k]),'t-SNE initial embedding shape mismatch')
      position=self%init_embedding
    else
      allocate(initial32(n,k))
      select case(trim(self%init))
      case('random')
        do i=1,n
          do j=1,k
            initial32(i,j)=real(rng%normal(),real32)*1.e-4_real32
          end do
        end do
      case('pca')
        call require(present(x),'t-SNE PCA initialization requires dense feature input')
        call require(self%metric/='precomputed'.or.associated(self%metric_function),'t-SNE PCA initialization requires feature input')
        call require(k<=min(n,size(x,2)),'invalid t-SNE PCA component count')
        centered=x-spread(sum(x,dim=1)/n,1,n)
        call randomized_svd(centered,k,rng,s,u,vt)
        do j=1,k
          index=maxloc(abs(vt(j,:)),dim=1)
          if(vt(j,index)<0) u(:,j)=-u(:,j)
          initial32(:,j)=real(u(:,j)*s(j),real32)
        end do
        mean32=tsne_sum32(initial32(:,1))/real(n,real32)
        scale32=sqrt(tsne_sum32((initial32(:,1)-mean32)**2)/real(n,real32))
        call require(scale32>0,'t-SNE PCA initialization has zero scale')
        initial32=initial32/scale32*1.e-4_real32
      case default
        call require(.false.,'unknown t-SNE initialization')
      end select
      position=real(initial32,dp)
    end if
    call require(maxval(abs(position))<sqrt(huge(1._dp)/k)/4,'t-SNE initial embedding exceeds working range')
    if(present(random_state))random_state=rng
  end subroutine
  subroutine optimize(self,position,probabilities,single,p)
    class(tsne), intent(inout) :: self
    real(dp), intent(inout) :: position(:,:),probabilities(:)
    logical, intent(in) :: single
    type(csr_matrix), intent(inout) :: p
    real(dp) :: error
    integer :: degrees,iteration
    logical :: auto_rate
    auto_rate=self%learning_rate==-1;self%learning_rate_=self%learning_rate
    if(auto_rate) self%learning_rate_=max(real(size(position,1),dp)/self%early_exaggeration/4,50._dp)
    degrees=max(self%n_components-1,1)
    probabilities=probabilities*self%early_exaggeration
    if(self%method=='barnes_hut') p%data=p%data*self%early_exaggeration
    call phase(0,250,250,.5_dp)
    probabilities=probabilities/self%early_exaggeration
    if(self%method=='barnes_hut') p%data=p%data/self%early_exaggeration
    if(iteration<250.or.self%max_iter>250) call phase(iteration+1,self%max_iter,self%n_iter_without_progress,.8_dp)
    self%embedding_=position;self%kl_divergence_=error;self%n_iter_=iteration
  contains
    subroutine phase(first,last,patience,momentum)
      integer, intent(in) :: first,last,patience
      real(dp), intent(in) :: momentum
      if(self%method=='barnes_hut') then
        call tsne_gradient_descent(position,probabilities,degrees,first,last,patience,momentum,self%learning_rate_, &
          self%min_grad_norm,single,auto_rate,error,iteration,bh_probabilities=p,angle=self%angle)
      else
        call tsne_gradient_descent(position,probabilities,degrees,first,last,patience,momentum,self%learning_rate_, &
          self%min_grad_norm,single,auto_rate,error,iteration)
      end if
    end subroutine
  end subroutine
  function tsne_fit_transform(self,x,init,random_state) result(embedding)
    class(tsne), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(in), optional :: init(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: embedding(:,:)
    call self%fit(x,init,random_state);embedding=self%embedding_
  end function
  function tsne_map_sparse(self,x,init,random_state) result(embedding)
    class(tsne), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    real(dp), intent(in), optional :: init(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp), allocatable :: embedding(:,:)
    call self%fit(x,init,random_state);embedding=self%embedding_
  end function
  subroutine fit_csc(self,x,init,random_state)
    class(tsne),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),optional,intent(in)::init(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    call self%fit(csr_from_csc(x),init,random_state)
  end subroutine
  function map_csc(self,x,init,random_state)result(z)
    class(tsne),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),optional,intent(in)::init(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    real(dp),allocatable::z(:,:)
    z=self%fit_transform(csr_from_csc(x),init,random_state)
  end function
end module
