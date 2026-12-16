module sklearn_cluster
  use sklearn_csc,only:csc_matrix,csr_from_csc
  use sklearn_clusterer_box,only:clusterer_box
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_dbscan,only:dbscan,dbscan_result
  use sklearn_kmeans_core,only:k_means,kmeans_result,kmeans_labels,kmeans_distances,kmeans_inertia
  use sklearn_kmeans_core,only:kmeans_initializer,kmeans_csr_initializer
  use sklearn_hierarchy,only:ward_tree,linkage_tree,hierarchy_result,linkage_metric,linkage_matrix_metric
  use sklearn_feature_extraction,only:feature_string
  use sklearn_feature_storage,only:composition_matrix,composition_validate
  use sklearn_sparse,only:csr_matrix
  use sklearn_neighbors,only:nearest_neighbors
  use sklearn_boosting_loss,only:bandwidth_sum=>boosting_sum
  use sklearn_kmeans_seeding, only: kmeans_plusplus
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use,intrinsic::ieee_exceptions,only:ieee_all,ieee_get_flag,ieee_set_flag, &
    ieee_get_halting_mode,ieee_set_halting_mode,ieee_status_type,ieee_get_status,ieee_set_status
  use sklearn_bisecting_kmeans, only: bisecting_kmeans
  use sklearn_minibatch_kmeans, only: mini_batch_kmeans
  use sklearn_bicluster, only: spectral_coclustering,spectral_biclustering
  use sklearn_hdbscan, only: hdbscan
  use sklearn_common
  use sklearn_legacy_rng, only: legacy_random_state
  use, intrinsic :: iso_fortran_env, only: real32,int64
  use sklearn_model_distances, only: pairwise_distances
  use sklearn_numeric_extmath,only:row_norms
  use sklearn_kernel_dispatch,only:kernel_blas_self_product,kernel_blas_inner_product,kernel_blas_dot,pairwise_kernels
  use sklearn_spectral, only: spectral_affinity_matrix,spectral_eigenvectors,spectral_discretize, &
    spectral_vectors_from_affinity
  use sklearn_spectral_qr,only:spectral_cluster_qr
  use sklearn_optics, only: optics,cluster_optics_dbscan,cluster_optics_xi,compute_optics_graph,optics_graph_result
  implicit none
  private
  public :: k_means,kmeans_result,kmeans_initializer,kmeans_csr_initializer
  public :: kmeans_plusplus
  public :: bisecting_kmeans,mini_batch_kmeans
  public :: spectral_coclustering,spectral_biclustering
  public :: hdbscan
  public :: optics,cluster_optics_dbscan,cluster_optics_xi,compute_optics_graph,optics_graph_result
  public :: ward_tree,linkage_tree,hierarchy_result
  public :: kmeans,dbscan,dbscan_result,agglomerative_clustering
  public :: mean_shift,estimate_bandwidth,get_bin_seeds,affinity_propagation,spectral_clustering
  public :: affinity_propagation_result,mean_shift_result
  public :: feature_agglomeration,feature_pooling
  abstract interface
    function spectral_affinity_kernel(x,y)result(value)
      import dp
      real(dp),intent(in)::x(:),y(:)
      real(dp)::value
    end function
    function connectivity_callback(x)result(graph)
      import dp,composition_matrix
      real(dp),intent(in)::x(:,:)
      type(composition_matrix)::graph
    end function
    function feature_pooling(group) result(values)
      import dp
      real(dp),intent(in)::group(:,:)
      real(dp),allocatable::values(:)
    end function
  end interface
  public :: birch
  ! CF tree contracts follow sklearn 1.6.1 cluster/_birch.py (BSD notices retained).
  type :: cf_summary
    integer :: count=0,child=0
    real(dp) :: squared_sum=0,norm=0
    real(dp), allocatable :: linear_sum(:),centroid(:)
  end type
  type :: cf_node
    integer :: used=0,previous=0,next=0
    logical :: leaf=.true.
    type(cf_summary), allocatable :: entries(:)
  end type
  type,extends(dense_transformer) :: birch
    type(clusterer_box),allocatable::n_clusters_estimator
    real(dp) :: threshold=.5_dp
    integer :: branching_factor=50,n_clusters=3,n_features_in_=0,n_samples_seen_=0
    logical :: compute_labels=.true.,insufficient_subclusters_=.false.
    real(dp), allocatable :: subcluster_centers_(:,:)
    integer, allocatable :: subcluster_labels_(:),labels_(:)
    type(cf_node), allocatable, private :: nodes(:)
    integer, private :: root=0,first_leaf=0,node_count=0,fitted_branching=0
    real(dp), private :: fitted_threshold=0
  contains
    procedure::fit_data=>birch_fit_data
    procedure::map_data=>birch_transform
    procedure::fit_storage=>birch_fit_storage
    procedure::fit_map_storage=>birch_fit_map_storage
    procedure::map_storage=>birch_map_storage
    procedure::feature_names=>birch_feature_names
    procedure::get_feature_names_out=>birch_names
    procedure::bridge_component_labels=>birch_component_labels
    procedure::bridge_labels=>birch_predict
    procedure::bridge_reset=>birch_constructor_reset
    procedure::is_fitted=>birch_is_fitted
    procedure::bridge_features=>birch_features
    procedure::bridge_supports=>birch_supports
    procedure,private::fit_dense=>birch_fit,fit_sparse=>birch_fit_sparse
    generic::fit=>fit_dense,fit_sparse
    procedure,private::partial_dense=>birch_partial_fit,partial_sparse=>birch_partial_sparse
    generic::partial_fit=>partial_dense,partial_sparse
    procedure,private::predict_dense=>birch_predict,predict_sparse=>birch_predict_sparse
    generic::predict=>predict_dense,predict_sparse
    procedure,private::transform_dense=>birch_transform,transform_sparse=>birch_transform_sparse
    generic::transform=>transform_dense,transform_sparse
    procedure,private::fit_predict_dense=>birch_fit_predict,fit_predict_sparse=>birch_fit_predict_sparse
    generic::fit_predict=>fit_predict_dense,fit_predict_sparse
    procedure,private::fit_transform_dense=>birch_fit_transform,fit_transform_sparse=>birch_fit_transform_sparse
    generic::fit_transform=>fit_transform_dense,fit_transform_sparse
  end type
  type :: kmeans
    integer :: n_clusters=8,n_init=10,max_iter=300,random_state=0,n_iter_=0,n_features_in_=0,n_init_effective_=0
    real(dp) :: tol=1.e-4_dp,inertia_=0
    character(16)::init='k-means++',algorithm='lloyd'
    logical :: converged_=.false.
    real(dp), allocatable :: initial_centers(:,:),cluster_centers_(:,:)
    integer, allocatable :: labels_(:)
    procedure(kmeans_initializer),pointer,nopass::init_callback=>null()
    procedure(kmeans_csr_initializer),pointer,nopass::init_csr_callback=>null()
  contains
    procedure,private::fit_dense=>kmeans_fit,fit_sparse=>kmeans_fit_sparse
    generic::fit=>fit_dense,fit_sparse
    procedure,private::predict_dense=>kmeans_predict,predict_sparse=>kmeans_predict_sparse
    generic::predict=>predict_dense,predict_sparse
    procedure,private::transform_dense=>kmeans_transform,transform_sparse=>kmeans_transform_sparse
    generic::transform=>transform_dense,transform_sparse
    procedure,private::fit_predict_dense=>kmeans_fit_predict,fit_predict_sparse=>kmeans_fit_predict_sparse
    generic::fit_predict=>fit_predict_dense,fit_predict_sparse
    procedure,private::fit_transform_dense=>kmeans_fit_transform,fit_transform_sparse=>kmeans_fit_transform_sparse
    generic::fit_transform=>fit_transform_dense,fit_transform_sparse
    procedure,private::score_dense=>kmeans_score,score_sparse=>kmeans_score_sparse
    generic::score=>score_dense,score_sparse
  end type
  type :: agglomerative_clustering
    procedure(linkage_metric),pointer,nopass::metric_function=>null()
    procedure(linkage_matrix_metric),pointer,nopass::metric_matrix_function=>null()
    procedure(connectivity_callback),pointer,nopass::connectivity_function=>null()
    integer :: n_clusters=2,n_clusters_=0,n_features_in_=0,n_leaves_=0,n_connected_components_=0
    character(16) :: linkage='ward',compute_full_tree='auto',metric='euclidean'
    logical :: compute_distances=.true.,compute_full_tree_=.true.,connectivity_completed_=.false.
    real(dp),allocatable :: distance_threshold,connectivity(:,:)
    logical,allocatable :: connectivity_mask(:,:)
    type(csr_matrix),allocatable :: connectivity_csr
    integer, allocatable :: labels_(:),children_(:,:)
    real(dp), allocatable :: distances_(:)
  contains
    procedure :: fit=>agg_fit
    procedure :: fit_predict=>agg_fit_predict
  end type
  ! sklearn 1.6.1 cluster/_agglomerative.py and _feature_agglomeration.py (BSD).
  type :: feature_agglomeration
    procedure(linkage_metric),pointer,nopass::metric_function=>null()
    procedure(linkage_matrix_metric),pointer,nopass::metric_matrix_function=>null()
    procedure(connectivity_callback),pointer,nopass::connectivity_function=>null()
    integer :: n_clusters=2,n_clusters_=0,n_features_in_=0,n_leaves_=0,n_connected_components_=0
    character(16) :: linkage='ward',pooling_func='mean',compute_full_tree='auto',metric='euclidean'
    logical :: compute_distances=.true.,compute_full_tree_=.true.,connectivity_completed_=.false.
    real(dp),allocatable :: distance_threshold,connectivity(:,:)
    logical,allocatable :: connectivity_mask(:,:)
    type(csr_matrix),allocatable :: connectivity_csr
    integer, allocatable :: labels_(:),children_(:,:)
    real(dp), allocatable :: distances_(:)
    procedure(feature_pooling),pointer,nopass::pooling_function=>null()
  contains
    procedure :: fit=>feature_agg_fit
    procedure :: transform=>feature_agg_transform
    procedure,private::inverse_matrix=>feature_agg_inverse,inverse_vector=>feature_agg_inverse_vector
    generic::inverse_transform=>inverse_matrix,inverse_vector
    procedure :: fit_transform=>feature_agg_fit_transform
    procedure :: get_feature_names_out=>feature_agg_names
  end type
  type :: mean_shift
    real(dp) :: bandwidth=-1,bandwidth_=0
    integer :: max_iter=300,n_iter_=0,min_bin_freq=1,n_features_in_=0
    logical :: cluster_all=.true.,converged_=.false.,bin_seeding=.false.,binning_failed_=.false.
    real(dp), allocatable :: seeds(:,:),cluster_centers_(:,:)
    integer, allocatable :: labels_(:)
  contains
    procedure :: fit=>mean_shift_fit
    procedure :: predict=>mean_shift_predict
    procedure :: fit_predict=>mean_shift_fit_predict
  end type
  type :: mean_shift_result
    real(dp),allocatable :: cluster_centers(:,:)
    integer,allocatable :: labels(:)
  end type
  interface mean_shift
    module procedure mean_shift_function
  end interface
  type :: affinity_propagation
    real(dp) :: damping=0.5_dp,preference=huge(1._dp)
    integer :: max_iter=200,convergence_iter=15,random_state=0,n_iter_=0,n_features_in_=0
    character(16) :: affinity='euclidean'
    logical :: converged_=.false.
    real(dp), allocatable :: affinity_matrix_(:,:),cluster_centers_(:,:),preference_values(:)
    integer, allocatable :: cluster_centers_indices_(:),labels_(:)
    type(csr_matrix),allocatable::cluster_centers_csr_
  contains
    procedure,private::fit_dense=>affinity_fit,fit_sparse=>affinity_fit_sparse
    generic::fit=>fit_dense,fit_sparse
    procedure,private::fit_predict_dense=>affinity_fit_predict,fit_predict_sparse=>affinity_map_sparse
    generic::fit_predict=>fit_predict_dense,fit_predict_sparse
    procedure,private::predict_dense=>affinity_predict,predict_sparse=>affinity_predict_sparse
    generic::predict=>predict_dense,predict_sparse
  end type
  type :: affinity_propagation_result
    integer,allocatable :: cluster_centers_indices(:),labels(:)
    integer :: n_iter=0
  end type
  interface affinity_propagation
    module procedure affinity_function_scalar,affinity_function_vector
  end interface
  type :: spectral_clustering
    integer :: n_clusters=8,n_neighbors=10,n_init=10,random_state=0,n_connected_components_=0,n_components=0,n_features_in_=0
    real(dp) :: gamma=1,degree=3,coef0=1
    character(32) :: affinity='rbf'
    character(20) :: assign_labels='kmeans'
    integer, allocatable :: labels_(:)
    real(dp), allocatable :: affinity_matrix_(:,:),embedding_(:,:)
    real(dp)::eigen_tol=-1
    character(16)::eigen_solver='dense',eigen_solver_used_=''
    integer::eigen_info_=0
    procedure(spectral_affinity_kernel),pointer,nopass::affinity_function=>null()
  contains
    procedure :: fit_dense=>spectral_fit,fit_csr=>spectral_fit_csr
    procedure,private::spectral_fit_csc
    generic :: fit=>fit_dense,fit_csr,spectral_fit_csc
    procedure :: fit_predict_dense=>spectral_fit_predict,fit_predict_csr=>spectral_fit_predict_csr
    procedure,private::spectral_fit_predict_csc
    generic :: fit_predict=>fit_predict_dense,fit_predict_csr,spectral_fit_predict_csc
  end type
  interface spectral_clustering
    module procedure spectral_clustering_dense_function,spectral_clustering_sparse_function
    module procedure spectral_clustering_dense_stream,spectral_clustering_sparse_stream
    module procedure spectral_clustering_csc_function,spectral_clustering_csc_stream
  end interface
contains
  ! sklearn 1.6.1 cluster/_mean_shift.py, _affinity_propagation.py and
  ! _spectral.py. See THIRD_PARTY_NOTICES.md for retained upstream attribution.
  ! sklearn 1.6.1 cluster/_mean_shift.py: insertion-ordered grid bins,
  ! nearest-even rounding and float32 seed storage; native queries stay real64.
  function get_bin_seeds(x,bin_size,min_bin_freq,binning_failed,float64_width) result(seeds)
    real(dp), intent(in) :: x(:,:),bin_size
    integer, optional, intent(in) :: min_bin_freq
    logical, optional, intent(out) :: binning_failed
    logical, optional, intent(in) :: float64_width
    logical :: wide
    real(dp), allocatable :: seeds(:,:),grid(:,:)
    real(dp) :: point(size(x,2)),v,t
    real(real32) :: width32,coordinate32
    integer, allocatable :: slots(:),frequency(:)
    integer :: n,p,threshold,capacity,i,j,pos,idx,used,selected,k
    integer(int64) :: hash,bits
    wide=.false.;if(present(float64_width)) wide=float64_width
    call check_x(x);n=size(x,1);p=size(x,2);threshold=1
    if(present(min_bin_freq)) threshold=min_bin_freq
    call require(threshold>=1,'min_bin_freq must be positive')
    call require(ieee_is_finite(bin_size),'bin_size must be finite')
    call require(bin_size>=0,'bin_size must be nonnegative')
    if(present(binning_failed)) binning_failed=.false.
    if(bin_size==0) then
      seeds=x;return
    end if
    if(bin_size<1) call require(maxval(abs(x))<=huge(1._dp)*bin_size,'bin coordinates overflow')
    call require(n<=huge(n)/4,'too many grid bin samples')
    capacity=1
    do while(capacity<2*n)
      capacity=2*capacity
    end do
    allocate(grid(n,p),frequency(n),slots(capacity));slots=0;frequency=0;used=0
    do i=1,n
      hash=0
      do j=1,p
        v=x(i,j)/bin_size;t=aint(v)
        if(abs(v-t)>.5_dp) t=t+sign(1._dp,v)
        if(abs(v-t)==.5_dp.and.mod(abs(t),2._dp)==1) t=t+sign(1._dp,v)
        if(t==0) t=0._dp
        point(j)=t;bits=transfer(t,bits)
        bits=ieor(bits,ishft(bits,-32));bits=ieor(bits,ishft(bits,-16))
        bits=ieor(bits,ishft(bits,-8));bits=ieor(bits,ishft(bits,-4))
        bits=ieor(bits,ishft(bits,-2));bits=ieor(bits,ishft(bits,-1))
        hash=ieor(ieor(ishft(hash,5),ishft(hash,-2)),bits)
      end do
      pos=int(iand(hash,int(capacity-1,int64)))+1
      do
        idx=slots(pos)
        if(idx==0) then
          used=used+1;idx=used;slots(pos)=idx;grid(idx,:)=point
          exit
        end if
        if(all(grid(idx,:)==point)) exit
        pos=mod(pos,capacity)+1
      end do
      frequency(idx)=frequency(idx)+1
    end do
    selected=count(frequency(:used)>=threshold)
    if(selected==n) then
      if(present(binning_failed)) binning_failed=.true.
      seeds=x;return
    end if
    allocate(seeds(selected,p));k=0
    if(selected==0) return
    if(.not.wide) then
      call require(bin_size<=real(huge(width32),dp),'bin_size exceeds float32 seed range')
      width32=real(bin_size,real32)
    end if
    do i=1,used
      if(frequency(i)<threshold) cycle
      k=k+1
      do j=1,p
        call require(abs(grid(i,j))<=real(huge(coordinate32),dp),'bin coordinate exceeds float32 seed range')
        coordinate32=real(grid(i,j),real32)
        if(wide) then
          if(bin_size>1) call require(abs(real(coordinate32,dp))<=huge(1._dp)/bin_size,'bin seed overflow')
          seeds(k,j)=real(coordinate32,dp)*bin_size
        else
          call require(abs(real(coordinate32,dp)*real(width32,dp))<=real(huge(width32),dp), &
            'bin seed exceeds float32 range')
          seeds(k,j)=real(coordinate32*width32,dp)
        end if
      end do
    end do
  end function
  real(dp) function estimate_bandwidth(x,quantile,n_samples,random_state,random_state_stream) result(bandwidth)
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(in), optional :: quantile
    integer, optional, intent(in) :: n_samples,random_state
    real(dp) :: q
    real(dp), allocatable :: d(:,:),sample(:,:)
    integer, allocatable :: permutation(:),indices(:,:)
    integer :: n,k,i,j,temp,seed,first,last
    type(legacy_random_state),optional,target,intent(inout)::random_state_stream
    type(legacy_random_state),target::local_rng
    type(legacy_random_state),pointer::rng
    type(nearest_neighbors) :: search
    logical :: flags(size(ieee_all)),modes(size(ieee_all))
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call check_x(x);q=0.3_dp;if(present(quantile)) q=quantile
    call require(ieee_is_finite(q),'bandwidth quantile must be finite')
    call require(q>=0.and.q<=1,'bandwidth quantile must be in [0,1]')
    seed=0;if(present(random_state)) seed=random_state
    if(present(random_state_stream))then
      rng=>random_state_stream
    else
      call local_rng%seed(seed);rng=>local_rng
    end if
    sample=x;n=size(x,1)
    if(present(n_samples)) then
      call require(n_samples>=1,'bandwidth n_samples must be positive')
      permutation=[(i,i=1,n)]
      do i=n,2,-1
        j=rng%integer_index(i);temp=permutation(i);permutation(i)=permutation(j);permutation(j)=temp
      end do
      sample=x(permutation(:min(n,n_samples)),:);n=size(sample,1)
    end if
    k=max(1,int(n*q));search%n_neighbors=k
    call search%fit(sample);bandwidth=0
    do first=1,n,500
      last=min(n,first+499)
      call search%kneighbors(sample(first:last,:),d,indices)
      bandwidth=bandwidth+bandwidth_sum(maxval(d,dim=2))
    end do
    bandwidth=bandwidth/n
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end function
  logical function mode_before(a,count_a,b,count_b) result(before)
    real(dp), intent(in) :: a(:),b(:)
    integer, intent(in) :: count_a,count_b
    integer :: j
    before=count_a>count_b
    if(count_a/=count_b) return
    do j=1,size(a)
      if(a(j)==b(j)) cycle
      before=a(j)>b(j); return
    end do
  end function
  function mean_shift_function(x,bandwidth,seeds,bin_seeding,min_bin_freq,cluster_all,max_iter) result(value)
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::bandwidth,seeds(:,:)
    logical,optional,intent(in)::bin_seeding,cluster_all
    integer,optional,intent(in)::min_bin_freq,max_iter
    type(mean_shift_result)::value
    type(mean_shift)::model
    if(present(bandwidth))then
      call require(ieee_is_finite(bandwidth),'mean_shift bandwidth must be finite')
      call require(bandwidth>0,'mean_shift explicit bandwidth must be positive')
      model%bandwidth=bandwidth
    end if
    if(present(bin_seeding))model%bin_seeding=bin_seeding
    if(present(min_bin_freq))model%min_bin_freq=min_bin_freq
    if(present(cluster_all))model%cluster_all=cluster_all
    if(present(max_iter))model%max_iter=max_iter
    call model%fit(x,seeds)
    value%cluster_centers=model%cluster_centers_;value%labels=model%labels_
  end function
  subroutine mean_shift_fit(self,x,seeds)
    class(mean_shift), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(in), optional :: seeds(:,:)
    real(dp), allocatable :: starts(:,:),centers(:,:),d(:,:)
    real(dp) :: center(size(x,2)),next(size(x,2))
    integer, allocatable :: counts(:),order(:),indices(:,:)
    logical, allocatable :: keep(:)
    logical :: done
    logical :: flags(size(ieee_all)),modes(size(ieee_all))
    type(nearest_neighbors) :: search
    type(csr_matrix) :: neighbors
    integer :: n,p,s,i,j,k,completed,valid_count,idx
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call check_x(x); n=size(x,1); p=size(x,2);self%n_features_in_=p
    call require(self%max_iter>=0,'MeanShift max_iter must be nonnegative')
    call require(self%min_bin_freq>=1,'MeanShift min_bin_freq must be positive')
    call require(ieee_is_finite(self%bandwidth),'MeanShift bandwidth must be finite')
    call require(self%bandwidth>0.or.self%bandwidth==-1,'MeanShift bandwidth must be positive or -1')
    self%bandwidth_=self%bandwidth
    if(self%bandwidth==-1) self%bandwidth_=estimate_bandwidth(x)
    call check_x(reshape([self%bandwidth_],[1,1]))
    self%binning_failed_=.false.
    if(present(seeds)) then
      call check_xy(transpose(seeds),p);starts=seeds
    else if(allocated(self%seeds))then
      call check_xy(transpose(self%seeds),p);starts=self%seeds
    else if(self%bin_seeding) then
      starts=get_bin_seeds(x,self%bandwidth_,self%min_bin_freq,self%binning_failed_,float64_width=self%bandwidth==-1)
    else
      starts=x
    end if
    call require(size(starts,1)>0,'no MeanShift seeds satisfy min_bin_freq')
    s=size(starts,1); allocate(centers(s,p),counts(s),order(s)); valid_count=0
    search%radius=self%bandwidth_;call search%fit(x)
    self%n_iter_=0; self%converged_=.true.
    do i=1,s
      center=starts(i,:); completed=0; done=.false.
      do
        neighbors=search%radius_neighbors_graph(reshape(center,[1,p]),mode='distance')
        k=size(neighbors%indices);if(k==0)exit
        if(p==1)then
          next(1)=(0._dp+bandwidth_sum(x(neighbors%indices,1)))/k
        else
          next=0
          do j=1,k
            next=next+x(neighbors%indices(j),:)
          end do
          next=next/k
        end if
        done=sqrt(kernel_blas_inner_product(next-center,next-center))<=1.e-3_dp*self%bandwidth_;center=next
        if(done.or.completed==self%max_iter) exit
        completed=completed+1
      end do
      self%n_iter_=max(self%n_iter_,completed)
      if(k==0) cycle
      self%converged_=self%converged_.and.done
      idx=0
      do j=1,valid_count
        if(all(centers(j,:)==center)) then
          idx=j; exit
        end if
      end do
      if(idx==0) then
        valid_count=valid_count+1; idx=valid_count
      end if
      centers(idx,:)=center; counts(idx)=k
    end do
    call require(valid_count>0,'no point within MeanShift bandwidth of any seed')
    order(:valid_count)=[(i,i=1,valid_count)]
    do i=2,valid_count
      idx=order(i); j=i-1
      do while(j>=1)
        if(.not.mode_before(centers(idx,:),counts(idx),centers(order(j),:),counts(order(j)))) exit
        order(j+1)=order(j); j=j-1
      end do
      order(j+1)=idx
    end do
    centers(:valid_count,:)=centers(order(:valid_count),:)
    allocate(keep(valid_count));keep=.true.
    call search%fit(centers(:valid_count,:))
    do i=1,valid_count
      if(.not.keep(i))cycle
      neighbors=search%radius_neighbors_graph(reshape(centers(i,:),[1,p]),mode='distance')
      keep(neighbors%indices)=.false.;keep(i)=.true.
    end do
    order=pack([(i,i=1,valid_count)],keep);self%cluster_centers_=centers(order,:)
    search%n_neighbors=1;call search%fit(self%cluster_centers_)
    call search%kneighbors(x,d,indices);self%labels_=indices(:,1)-1
    if(.not.self%cluster_all)then
      where(d(:,1)>self%bandwidth_)self%labels_=-1
    end if
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end subroutine
  function mean_shift_predict(self,x) result(labels)
    class(mean_shift), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: labels(size(x,1))
    real(dp),allocatable :: d(:,:)
    integer,allocatable :: indices(:,:)
    type(nearest_neighbors) :: search
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%cluster_centers_),'MeanShift is not fitted')
    call check_x(x);call require(size(x,2)==self%n_features_in_,'MeanShift feature count mismatch')
    ! Source predict uses brute pairwise_distances_argmin, independently of
    ! the automatic backend used for fit's final nearest-center assignment.
    search%algorithm='brute';search%n_neighbors=1;call search%fit(self%cluster_centers_)
    call search%kneighbors(x,d,indices);labels=indices(:,1)-1
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end function
  function mean_shift_fit_predict(self,x,seeds) result(labels)
    class(mean_shift), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp),intent(in),optional::seeds(:,:)
    integer :: labels(size(x,1))
    call self%fit(x,seeds); labels=self%labels_
  end function
  function affinity_function_scalar(s,preference,damping,max_iter,convergence_iter,random_state,random_state_stream) result(value)
    real(dp),intent(in)::s(:,:)
    real(dp),optional,intent(in)::preference,damping
    integer,optional,intent(in)::max_iter,convergence_iter,random_state
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    type(affinity_propagation_result)::value
    type(affinity_propagation)::model
    model%affinity='precomputed'
    if(present(preference))model%preference_values=[preference]
    if(present(damping))model%damping=damping
    if(present(max_iter))model%max_iter=max_iter
    if(present(convergence_iter))model%convergence_iter=convergence_iter
    if(present(random_state))model%random_state=random_state
    call model%fit(s,random_state_stream)
    value%cluster_centers_indices=model%cluster_centers_indices_
    value%labels=model%labels_;value%n_iter=model%n_iter_
  end function
  function affinity_function_vector(s,preference,damping,max_iter,convergence_iter,random_state,random_state_stream) result(value)
    real(dp),intent(in)::s(:,:),preference(:)
    real(dp),optional,intent(in)::damping
    integer,optional,intent(in)::max_iter,convergence_iter,random_state
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    type(affinity_propagation_result)::value
    type(affinity_propagation)::model
    model%affinity='precomputed';model%preference_values=preference
    if(present(damping))model%damping=damping
    if(present(max_iter))model%max_iter=max_iter
    if(present(convergence_iter))model%convergence_iter=convergence_iter
    if(present(random_state))model%random_state=random_state
    call model%fit(s,random_state_stream)
    value%cluster_centers_indices=model%cluster_centers_indices_
    value%labels=model%labels_;value%n_iter=model%n_iter_
  end function
  subroutine affinity_controls(self)
    class(affinity_propagation),intent(in)::self
    call require(ieee_is_finite(self%damping),'AffinityPropagation damping must be finite')
    call require(self%random_state>=0,'AffinityPropagation random_state must be nonnegative')
    if(allocated(self%preference_values))then
      call require(size(self%preference_values)>0,'AffinityPropagation preferences must not be empty')
      call require(all(ieee_is_finite(self%preference_values)),'AffinityPropagation preferences must be finite')
    else
      call check_x(reshape([self%preference],[1,1]))
    end if
    call require(self%damping>=0.5_dp.and.self%damping<1.and.self%max_iter>0.and.self%convergence_iter>0, &
      'invalid AffinityPropagation controls')
  end subroutine

  subroutine affinity_fit(self,x,random_state_stream)
    class(affinity_propagation),intent(inout)::self
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::norms(:)
    integer::n,i
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call check_x(x);n=size(x,1);self%n_features_in_=size(x,2)
    call affinity_controls(self)
    select case(self%affinity)
    case('euclidean')
      norms=row_norms(x,squared=.true.)
      self%affinity_matrix_=-2*kernel_blas_self_product(x)
      self%affinity_matrix_=self%affinity_matrix_+spread(norms,2,n)
      self%affinity_matrix_=self%affinity_matrix_+spread(norms,1,n)
      self%affinity_matrix_=-max(self%affinity_matrix_,0._dp)
      do i=1,n
        self%affinity_matrix_(i,i)=0
      end do
    case('precomputed')
      call require(size(x,2)==n,'affinity similarities must be square'); self%affinity_matrix_=x
    case default; call require(.false.,'unknown AffinityPropagation affinity')
    end select
    call affinity_cluster(self,random_state_stream)
    if(self%affinity=='euclidean')then
      self%cluster_centers_=x(self%cluster_centers_indices_,:)
      if(allocated(self%cluster_centers_csr_))deallocate(self%cluster_centers_csr_)
    end if
    call ieee_set_status(status)
  end subroutine

  subroutine affinity_cluster(self,random_state_stream)
    class(affinity_propagation),intent(inout)::self
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    real(dp), allocatable :: s(:,:),a(:,:),r(:,:),tmp(:,:),col(:),flat(:),preferences(:)
    integer, allocatable :: exemplars(:),assignment(:),members(:),sorted(:)
    logical, allocatable :: history(:,:),chosen(:)
    real(dp) :: pref,first,second
    integer :: n,i,j,k,it,idx
    type(legacy_random_state) :: rng
    logical :: equal
    n=size(self%affinity_matrix_,1)
    s=self%affinity_matrix_; pref=self%preference
    if(.not.allocated(self%preference_values).and.pref==huge(1._dp)) then
      flat=reshape(s,[n*n]); sorted=argsort(flat)
      pref=0.5_dp*(flat(sorted((n*n+1)/2))+flat(sorted(n*n/2+1)))
    end if
    allocate(preferences(n));preferences=pref
    if(allocated(self%preference_values))then
      do i=1,n
        preferences(i)=self%preference_values(1+mod(i-1,size(self%preference_values)))
      end do
    end if
    equal=all(preferences==preferences(1))
    if(allocated(self%preference_values))equal=all(self%preference_values==self%preference_values(1))
    do j=1,n
      do i=1,n
        if(i==j) cycle
        if(s(i,j)/=s(1,n)) equal=.false.
      end do
    end do
    self%n_iter_=0; self%converged_=.false.
    if(n==1.or.equal) then
      if(preferences(1)>s(1,n)) then
        self%cluster_centers_indices_=[(i,i=1,n)]; self%labels_=[(i-1,i=1,n)]
      else
        self%cluster_centers_indices_=[1]; self%labels_=spread(0,1,n)
      end if
      self%converged_=.true.
    else
      allocate(a(n,n),r(n,n),tmp(n,n),col(n),history(n,self%convergence_iter),chosen(n),assignment(n))
      do i=1,n
        s(i,i)=preferences(i)
      end do
      call rng%seed(self%random_state)
      if(present(random_state_stream))rng=random_state_stream
      ! NumPy fills standard_normal matrices in row-major order.
      do i=1,n
        do j=1,n
          s(i,j)=s(i,j)+(epsilon(1._dp)*s(i,j)+100*tiny(1._dp))*rng%normal()
        end do
      end do
      a=0; r=0; history=.false.
      do it=1,self%max_iter
        tmp=a+s
        do i=1,n
          idx=maxloc(tmp(i,:),dim=1); first=tmp(i,idx); tmp(i,idx)=-huge(1._dp); second=maxval(tmp(i,:))
          tmp(i,:)=s(i,:)-first; tmp(i,idx)=s(i,idx)-second
        end do
        r=self%damping*r+(1-self%damping)*tmp; tmp=max(r,0._dp)
        do i=1,n
          tmp(i,i)=r(i,i)
        end do
        col=sum(tmp,dim=1)
        do j=1,n
          do i=1,n
            if(i==j) then
              tmp(i,j)=col(j)-r(j,j)
            else
              tmp(i,j)=min(0._dp,col(j)-tmp(i,j))
            end if
          end do
        end do
        a=self%damping*a+(1-self%damping)*tmp
        chosen=[(a(i,i)+r(i,i)>0,i=1,n)]; history(:,mod(it-1,self%convergence_iter)+1)=chosen
        self%n_iter_=it
        if(it>self%convergence_iter.and.any(chosen)) then
          if(all(all(history,dim=2).or..not.any(history,dim=2))) then
            self%converged_=.true.; exit
          end if
        end if
      end do
      exemplars=pack([(i,i=1,n)],chosen); k=size(exemplars)
      if(k>0) then
        assignment=maxloc(s(:,exemplars),dim=2)
        do i=1,k
          assignment(exemplars(i))=i
        end do
        do i=1,k
          members=pack([(j,j=1,n)],assignment==i)
          idx=maxloc(sum(s(members,members),dim=1),dim=1); exemplars(i)=members(idx)
        end do
        assignment=maxloc(s(:,exemplars),dim=2)
        do i=1,k
          assignment(exemplars(i))=i
        end do
        self%cluster_centers_indices_=unique_labels(exemplars(assignment))
        self%labels_=[(label_index(self%cluster_centers_indices_,exemplars(assignment(i)))-1,i=1,n)]
      else
        self%cluster_centers_indices_=pack([(i,i=1,n)],chosen); self%labels_=spread(-1,1,n)
      end if
      if(present(random_state_stream))random_state_stream=rng
    end if
    self%affinity_matrix_=s
  end subroutine

  subroutine affinity_sparse_check(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'AffinityPropagation CSR data must be nonempty')
    call require(all(ieee_is_finite(x%data)),'AffinityPropagation CSR data must be finite')
  end subroutine

  function affinity_center_rows(x,ids)result(y)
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

  subroutine affinity_fit_sparse(self,x,random_state_stream)
    class(affinity_propagation),intent(inout)::self
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::norms(:),transposed_data(:),products(:)
    integer,allocatable::column_ptr(:),transposed_rows(:)
    integer::i,j,e,f,n,c,at
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call affinity_sparse_check(x);n=x%n_rows
    call affinity_controls(self)
    call require(self%affinity=='euclidean'.or.self%affinity=='precomputed','unknown AffinityPropagation affinity')
    call require(self%affinity=='euclidean','AffinityPropagation precomputed similarities require dense input')
    self%n_features_in_=x%n_cols;allocate(norms(n));norms=0
    do i=1,n
      do e=x%indptr(i),x%indptr(i+1)-1;norms(i)=norms(i)+x%data(e)*x%data(e);end do
    end do
    if(allocated(self%affinity_matrix_))deallocate(self%affinity_matrix_)
    allocate(self%affinity_matrix_(n,n))
    call require(x%n_cols<huge(1),'AffinityPropagation CSR feature width exceeds index capacity')
    allocate(column_ptr(x%n_cols+1),transposed_rows(size(x%data)),transposed_data(size(x%data)),products(n))
    column_ptr=0
    do e=1,size(x%indices);c=x%indices(e);column_ptr(c+1)=column_ptr(c+1)+1;end do
    column_ptr(1)=1
    do c=1,x%n_cols;column_ptr(c+1)=column_ptr(c+1)+column_ptr(c);end do
    do j=1,n
      do e=x%indptr(j),x%indptr(j+1)-1
        c=x%indices(e);at=column_ptr(c)
        transposed_rows(at)=j;transposed_data(at)=x%data(e);column_ptr(c)=at+1
      end do
    end do
    do c=x%n_cols,1,-1;column_ptr(c+1)=column_ptr(c);end do
    column_ptr(1)=1
    do i=1,n
      products=0
      ! CSR @ CSR.T uses stored left-entry order and the transposed column list.
      do e=x%indptr(i),x%indptr(i+1)-1
        c=x%indices(e)
        do f=column_ptr(c),column_ptr(c+1)-1
          j=transposed_rows(f);products(j)=products(j)+x%data(e)*transposed_data(f)
        end do
      end do
      do j=1,n
        self%affinity_matrix_(i,j)=-max(0._dp,(-2*products(j)+norms(i))+norms(j))
      end do
      self%affinity_matrix_(i,i)=-0._dp
    end do
    call affinity_cluster(self,random_state_stream)
    self%cluster_centers_csr_=affinity_center_rows(x,self%cluster_centers_indices_)
    if(allocated(self%cluster_centers_))deallocate(self%cluster_centers_)
    call ieee_set_status(status)
  end subroutine

  function affinity_map_sparse(self,x,random_state_stream)result(labels)
    class(affinity_propagation),intent(inout)::self
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    type(csr_matrix),intent(in)::x
    integer::labels(x%n_rows)
    call self%fit(x,random_state_stream);labels=self%labels_
  end function

  function affinity_fit_predict(self,x,random_state_stream) result(labels)
    class(affinity_propagation), intent(inout) :: self
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    real(dp), intent(in) :: x(:,:)
    integer :: labels(size(x,1))
    call self%fit(x,random_state_stream); labels=self%labels_
  end function
  function affinity_predict(self,x) result(labels)
    class(affinity_propagation), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: labels(size(x,1))
    real(dp),allocatable::d(:,:)
    type(nearest_neighbors)::search
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%labels_),'AffinityPropagation is not fitted')
    call check_x(x)
    call require(size(x,2)==self%n_features_in_,'AffinityPropagation query feature count mismatch')
    labels=-1
    if(allocated(self%cluster_centers_csr_))then
      if(self%cluster_centers_csr_%n_rows>0)then
        search%metric='euclidean';search%algorithm='brute';search%n_neighbors=1
        call search%fit(self%cluster_centers_csr_);call search%kneighbors(x,distances,indices)
        labels=indices(:,1)-1
      end if
    else
      call require(allocated(self%cluster_centers_),'affinity prediction requires feature-input fitting')
      if(size(self%cluster_centers_,1)>0)then
        call require(size(self%cluster_centers_,2)==size(x,2),'AffinityPropagation retained center feature mismatch')
        d=pairwise_distances(x,self%cluster_centers_);labels=minloc(d,dim=2)-1
      end if
    end if
    call ieee_set_status(status)
  end function

  function affinity_predict_sparse(self,x)result(labels)
    class(affinity_propagation),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer::labels(x%n_rows)
    type(nearest_neighbors)::search
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%labels_),'AffinityPropagation is not fitted')
    call affinity_sparse_check(x)
    call require(x%n_cols==self%n_features_in_,'AffinityPropagation query feature count mismatch')
    labels=-1;search%metric='euclidean';search%algorithm='brute';search%n_neighbors=1
    if(allocated(self%cluster_centers_csr_))then
      if(self%cluster_centers_csr_%n_rows==0)then
        call ieee_set_status(status);return
      end if
      call search%fit(self%cluster_centers_csr_)
    else
      call require(allocated(self%cluster_centers_),'affinity prediction requires feature-input fitting')
      if(size(self%cluster_centers_,1)==0)then
        call ieee_set_status(status);return
      end if
      call search%fit(self%cluster_centers_)
    end if
    call search%kneighbors(x,distances,indices);labels=indices(:,1)-1
    call ieee_set_status(status)
  end function
  subroutine spectral_fit(self,x,random_state)
    class(spectral_clustering), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    call spectral_controls(self,present(random_state))
    call check_x(x)
    call require(size(x,1)>=2,'spectral clustering requires at least two samples')
    self%n_features_in_=size(x,2)
    if(associated(self%affinity_function))then
      self%affinity_matrix_=pairwise_kernels(x,metric=self%affinity_function)
    else
      self%affinity_matrix_=spectral_affinity_matrix(x,self%affinity,self%gamma,self%n_neighbors,self%degree,self%coef0)
    end if
    call spectral_finish(self,.not.associated(self%affinity_function).and.any(self%affinity==[character(32)::'nearest_neighbors','precomputed_nearest_neighbors']),random_state)
  end subroutine
  subroutine spectral_fit_csr(self,x,random_state)
    class(spectral_clustering),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    call spectral_controls(self,present(random_state))
    call x%validate()
    call require(x%n_rows>=2.and.x%n_cols>0,'spectral sparse input must have at least two rows and one feature')
    self%n_features_in_=x%n_cols
    if(associated(self%affinity_function))then
      self%affinity_matrix_=pairwise_kernels(x,metric=self%affinity_function)
    else
      self%affinity_matrix_=spectral_affinity_matrix(x,self%affinity,self%gamma,self%n_neighbors,self%degree,self%coef0)
    end if
    call spectral_finish(self,.not.associated(self%affinity_function).and.any(self%affinity==[character(32)::'nearest_neighbors','precomputed_nearest_neighbors','precomputed']),random_state)
  end subroutine
  subroutine spectral_controls(self,borrowed)
    class(spectral_clustering),intent(in)::self
    logical,intent(in)::borrowed
    call require(self%n_clusters>0.and.self%n_components>=0,'invalid spectral cluster/component count')
    call require(any(self%eigen_solver==[character(16)::'dense','arpack','lobpcg']),'unsupported spectral clustering eigen_solver')
    call require(ieee_is_finite(self%eigen_tol),'spectral clustering eigen_tol must be finite')
    call require(self%eigen_tol>=0.or.self%eigen_tol==-1,'spectral clustering eigen_tol must be nonnegative or -1 for auto')
    call require(self%n_init>0.and.self%n_neighbors>0,'invalid spectral integer controls')
    if(.not.borrowed)call require(self%random_state>=0,'invalid spectral integer controls')
    call require(all(ieee_is_finite([self%gamma,self%degree,self%coef0])),'spectral kernel controls must be finite')
    call require(self%gamma>=0.and.self%degree>=0,'spectral gamma and degree must be nonnegative')
    call require(associated(self%affinity_function).or.any(self%affinity==[character(32)::'linear','rbf','poly','polynomial','sigmoid','cosine', &
      'laplacian','chi2','additive_chi2','nearest_neighbors','precomputed','precomputed_nearest_neighbors']), &
      'unknown spectral affinity')
    call require(any(self%assign_labels==[character(20)::'kmeans','cluster_qr','discretize']), &
      'unknown spectral assignment')
  end subroutine
  subroutine spectral_finish(self,source_sparse,random_state)
    class(spectral_clustering),intent(inout)::self
    logical,intent(in)::source_sparse
    type(legacy_random_state),optional,intent(inout)::random_state
    type(kmeans_result) :: result
    type(legacy_random_state)::discrete_rng
    real(dp)::draw
    integer :: n,k,c,i,seed
    if(self%eigen_solver/='dense')then
      call spectral_finish_iterative(self,source_sparse,random_state);return
    end if
    seed=self%random_state;if(present(random_state))seed=0
    if(present(random_state))discrete_rng=random_state
    self%eigen_solver_used_='dense';self%eigen_info_=0
    n=size(self%affinity_matrix_,1); k=self%n_clusters
    c=self%n_components;if(c==0)c=k
    self%embedding_=spectral_vectors_from_affinity(self%affinity_matrix_,c,.false.,self%n_connected_components_,source_sparse)
    c=size(self%embedding_,2)
    if(self%assign_labels=='kmeans'.or.self%assign_labels=='discretize')then
      if(.not.present(random_state))call discrete_rng%seed(seed)
      ! Default Source ARPACK initialization consumes one uniform per sample
      ! before handing the same RandomState to discretize.
      do i=1,n
        draw=discrete_rng%uniform()
      end do
    end if
    if(self%assign_labels=='kmeans')then
      result=k_means(self%embedding_,k,n_init=self%n_init,random_state=seed, &
        random_state_stream=discrete_rng)
      self%labels_=result%labels
    else if(self%assign_labels=='discretize')then
      if(c==1)then
        ! A successful one-column Source discretization always returns zero.
        ! Dense eigenvectors can have exact zero rows where ARPACK has noise.
        self%labels_=spread(0,1,n)
      else
        self%labels_=spectral_discretize(self%embedding_,rng=discrete_rng)
      end if
    else
      self%labels_=spectral_cluster_qr(self%embedding_)
    end if
    if(present(random_state))random_state=discrete_rng
  end subroutine
  subroutine spectral_finish_iterative(self,source_sparse,random_state)
    class(spectral_clustering),intent(inout)::self
    logical,intent(in)::source_sparse
    type(legacy_random_state),optional,intent(inout)::random_state
    type(legacy_random_state)::state
    type(kmeans_result)::result
    integer::c,seed
    c=self%n_components;if(c==0)c=self%n_clusters
    seed=self%random_state
    if(present(random_state))then
      state=random_state;seed=0
    else
      call state%seed(seed)
    end if
    self%embedding_=spectral_vectors_from_affinity(self%affinity_matrix_,c,.false.,self%n_connected_components_, &
      source_sparse,eigen_solver=self%eigen_solver,eigen_tol=self%eigen_tol, &
      solver_used=self%eigen_solver_used_,solver_info=self%eigen_info_,rng=state)
    select case(self%assign_labels)
    case('kmeans')
      result=k_means(self%embedding_,self%n_clusters,n_init=self%n_init,random_state=seed,random_state_stream=state)
      self%labels_=result%labels
    case('discretize')
      self%labels_=spectral_discretize(self%embedding_,rng=state)
    case('cluster_qr')
      self%labels_=spectral_cluster_qr(self%embedding_)
    end select
    if(present(random_state))random_state=state
  end subroutine
  function spectral_clustering_dense_function(affinity,n_clusters,n_components,eigen_solver,random_state,n_init,eigen_tol,assign_labels)result(labels)
    real(dp),intent(in)::affinity(:,:)
    integer,optional,intent(in)::n_clusters,n_components,random_state,n_init
    character(*),optional,intent(in)::eigen_solver,assign_labels
    real(dp),optional,intent(in)::eigen_tol
    integer::labels(size(affinity,1))
    type(spectral_clustering)::model
    call spectral_function_controls(model,n_clusters,n_components,eigen_solver,random_state,n_init,eigen_tol,assign_labels)
    call model%fit(affinity);labels=model%labels_
  end function
  function spectral_clustering_sparse_function(affinity,n_clusters,n_components,eigen_solver,random_state,n_init,eigen_tol,assign_labels)result(labels)
    type(csr_matrix),intent(in)::affinity
    integer,optional,intent(in)::n_clusters,n_components,random_state,n_init
    character(*),optional,intent(in)::eigen_solver,assign_labels
    real(dp),optional,intent(in)::eigen_tol
    integer::labels(affinity%n_rows)
    type(spectral_clustering)::model
    call spectral_function_controls(model,n_clusters,n_components,eigen_solver,random_state,n_init,eigen_tol,assign_labels)
    call model%fit(affinity);labels=model%labels_
  end function
  function spectral_clustering_dense_stream(affinity,random_state,n_clusters,n_components,eigen_solver,n_init,eigen_tol,assign_labels)result(labels)
    real(dp),intent(in)::affinity(:,:)
    integer,optional,intent(in)::n_clusters,n_components,n_init
    type(legacy_random_state),intent(inout)::random_state
    character(*),optional,intent(in)::eigen_solver,assign_labels
    real(dp),optional,intent(in)::eigen_tol
    integer::labels(size(affinity,1))
    type(spectral_clustering)::model
    call spectral_function_controls(model,n_clusters=n_clusters,n_components=n_components,eigen_solver=eigen_solver, &
      n_init=n_init,eigen_tol=eigen_tol,assign_labels=assign_labels)
    call model%fit(affinity,random_state);labels=model%labels_
  end function
  function spectral_clustering_sparse_stream(affinity,random_state,n_clusters,n_components,eigen_solver,n_init,eigen_tol,assign_labels)result(labels)
    type(csr_matrix),intent(in)::affinity
    integer,optional,intent(in)::n_clusters,n_components,n_init
    type(legacy_random_state),intent(inout)::random_state
    character(*),optional,intent(in)::eigen_solver,assign_labels
    real(dp),optional,intent(in)::eigen_tol
    integer::labels(affinity%n_rows)
    type(spectral_clustering)::model
    call spectral_function_controls(model,n_clusters=n_clusters,n_components=n_components,eigen_solver=eigen_solver, &
      n_init=n_init,eigen_tol=eigen_tol,assign_labels=assign_labels)
    call model%fit(affinity,random_state);labels=model%labels_
  end function
  subroutine spectral_function_controls(model,n_clusters,n_components,eigen_solver,random_state,n_init,eigen_tol,assign_labels)
    type(spectral_clustering),intent(out)::model
    integer,optional,intent(in)::n_clusters,n_components,random_state,n_init
    character(*),optional,intent(in)::eigen_solver,assign_labels
    real(dp),optional,intent(in)::eigen_tol
    model%affinity='precomputed';model%eigen_solver='arpack'
    if(present(n_clusters))model%n_clusters=n_clusters
    if(present(n_components))model%n_components=n_components
    if(present(eigen_solver))model%eigen_solver=eigen_solver
    if(present(random_state))model%random_state=random_state
    if(present(n_init))model%n_init=n_init
    if(present(eigen_tol))model%eigen_tol=eigen_tol
    if(present(assign_labels))model%assign_labels=assign_labels
  end subroutine
  function spectral_fit_predict(self,x,random_state) result(labels)
    class(spectral_clustering), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(legacy_random_state),optional,intent(inout)::random_state
    integer :: labels(size(x,1))
    call self%fit(x,random_state); labels=self%labels_
  end function
  function spectral_fit_predict_csr(self,x,random_state)result(labels)
    class(spectral_clustering),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    integer::labels(x%n_rows)
    call self%fit(x,random_state);labels=self%labels_
  end function
  subroutine kmeans_store(self,result)
    class(kmeans),intent(inout)::self
    type(kmeans_result),intent(in)::result
    self%cluster_centers_=result%centers;self%labels_=result%labels
    self%inertia_=result%inertia;self%n_iter_=result%n_iter;self%converged_=result%converged
    self%n_features_in_=size(result%centers,2);self%n_init_effective_=result%n_init
  end subroutine
  subroutine kmeans_fit(self,x,init_centers,sample_weight,random_state_stream)
    class(kmeans),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::init_centers(:,:),sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    type(kmeans_result)::result
    if(self%init=='callable')call require(associated(self%init_callback),'KMeans initializer callback is not associated for this storage')
    if(present(init_centers))then
      result=k_means(x,self%n_clusters,sample_weight=sample_weight,init=self%init,n_init=self%n_init, &
        max_iter=self%max_iter,tol=self%tol,random_state=self%random_state,init_centers=init_centers,algorithm=self%algorithm,random_state_stream=random_state_stream,init_callback=self%init_callback)
    else
      result=k_means(x,self%n_clusters,sample_weight=sample_weight,init=self%init,n_init=self%n_init, &
        max_iter=self%max_iter,tol=self%tol,random_state=self%random_state,init_centers=self%initial_centers, &
        algorithm=self%algorithm,random_state_stream=random_state_stream,init_callback=self%init_callback)
    end if
    call kmeans_store(self,result)
  end subroutine
  function kmeans_transform(self,x)result(d)
    class(kmeans),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::d(:,:)
    call require(allocated(self%cluster_centers_),'kmeans is not fitted')
    d=kmeans_distances(x,self%cluster_centers_)
  end function
  function kmeans_predict(self,x)result(labels)
    class(kmeans),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer::labels(size(x,1))
    call require(allocated(self%cluster_centers_),'kmeans is not fitted')
    labels=kmeans_labels(x,self%cluster_centers_)
  end function
  function kmeans_fit_predict(self,x,sample_weight,random_state_stream)result(labels)
    class(kmeans),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    integer::labels(size(x,1))
    call self%fit(x,sample_weight=sample_weight,random_state_stream=random_state_stream);labels=self%labels_
  end function
  function kmeans_fit_transform(self,x,sample_weight,random_state_stream)result(d)
    class(kmeans),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    real(dp),allocatable::d(:,:)
    call self%fit(x,sample_weight=sample_weight,random_state_stream=random_state_stream);d=self%transform(x)
  end function
  real(dp)function kmeans_score(self,x,sample_weight)result(value)
    class(kmeans),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call require(allocated(self%cluster_centers_),'kmeans is not fitted')
    value=-kmeans_inertia(x,self%cluster_centers_,sample_weight)
  end function
  subroutine kmeans_fit_sparse(self,x,init_centers,sample_weight,random_state_stream)
    class(kmeans),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::init_centers(:,:),sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    type(kmeans_result)::result
    if(self%init=='callable')call require(associated(self%init_csr_callback),'KMeans initializer callback is not associated for this storage')
    if(present(init_centers))then
      result=k_means(x,self%n_clusters,sample_weight=sample_weight,init=self%init,n_init=self%n_init, &
        max_iter=self%max_iter,tol=self%tol,random_state=self%random_state,init_centers=init_centers,algorithm=self%algorithm,random_state_stream=random_state_stream,init_csr_callback=self%init_csr_callback)
    else
      result=k_means(x,self%n_clusters,sample_weight=sample_weight,init=self%init,n_init=self%n_init, &
        max_iter=self%max_iter,tol=self%tol,random_state=self%random_state,init_centers=self%initial_centers, &
        algorithm=self%algorithm,random_state_stream=random_state_stream,init_csr_callback=self%init_csr_callback)
    end if
    call kmeans_store(self,result)
  end subroutine
  function kmeans_transform_sparse(self,x)result(d)
    class(kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::d(:,:)
    call require(allocated(self%cluster_centers_),'kmeans is not fitted')
    d=kmeans_distances(x,self%cluster_centers_)
  end function
  function kmeans_predict_sparse(self,x)result(labels)
    class(kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer::labels(x%n_rows)
    call require(allocated(self%cluster_centers_),'kmeans is not fitted')
    labels=kmeans_labels(x,self%cluster_centers_)
  end function
  function kmeans_fit_predict_sparse(self,x,sample_weight,random_state_stream)result(labels)
    class(kmeans),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    integer::labels(x%n_rows)
    call self%fit(x,sample_weight=sample_weight,random_state_stream=random_state_stream);labels=self%labels_
  end function
  function kmeans_fit_transform_sparse(self,x,sample_weight,random_state_stream)result(d)
    class(kmeans),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    real(dp),allocatable::d(:,:)
    call self%fit(x,sample_weight=sample_weight,random_state_stream=random_state_stream);d=self%transform(x)
  end function
  real(dp)function kmeans_score_sparse(self,x,sample_weight)result(value)
    class(kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    call require(allocated(self%cluster_centers_),'kmeans is not fitted')
    value=-kmeans_inertia(x,self%cluster_centers_,sample_weight)
  end function
  subroutine agg_fit(self,x)
    class(agglomerative_clustering),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    call check_x(x)
    call require(size(x,1)>=2,'agglomerative fitting needs at least two samples')
    call require(any(self%compute_full_tree==[character(16)::'auto','true','false']),'invalid compute_full_tree')
    call require(any(self%linkage==[character(16)::'ward','single','complete','average']),'unknown linkage')
    if(.not.associated(self%metric_function).and..not.associated(self%metric_matrix_function)) &
      call require(self%metric/='p'.and.self%metric/='infinity','p and infinity aliases are not valid estimator metrics')
    call agg_tree_fit(self,x)
  end subroutine
  ! sklearn 1.6.1 AgglomerativeClustering._fit: auto full-tree heuristic,
  ! threshold cluster counts and structured partial trees. Full cuts retain
  ! Python heap storage order; partial cuts enumerate sorted root IDs.
  subroutine agg_tree_fit(self,x)
    class(agglomerative_clustering),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(hierarchy_result)::tree
    type(composition_matrix)::callback_graph
    integer,allocatable::parent(:),root_labels(:)
    integer::n,clusters,requested,connections,i,k,root,node,next,total
    logical::full,distances,structured,threshold
    logical::modes(size(ieee_all)),flags(size(ieee_all))
    n=size(x,1);threshold=allocated(self%distance_threshold)
    if(self%linkage=='ward')call require(self%metric=='euclidean'.and..not.associated(self%metric_function).and. &
      .not.associated(self%metric_matrix_function),'Ward requires Euclidean metric')
    call require((self%n_clusters==0).eqv.threshold,'set exactly one of n_clusters or distance_threshold')
    if(threshold)then
      call require(ieee_is_finite(self%distance_threshold),'distance_threshold must be finite')
      call require(self%distance_threshold>=0,'distance_threshold must be nonnegative')
      call require(self%compute_full_tree/='false','distance_threshold requires a full tree')
    else
      call require(self%n_clusters>0.and.self%n_clusters<=n,'invalid agglomerative cluster count')
    end if
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    connections=0
    if(allocated(self%connectivity))connections=connections+1
    if(allocated(self%connectivity_mask))connections=connections+1
    if(allocated(self%connectivity_csr))connections=connections+1
    if(associated(self%connectivity_function))then
      callback_graph=self%connectivity_function(x)
      call composition_validate(callback_graph)
      connections=1
    else
      call require(connections<=1,'choose one agglomerative connectivity representation')
    end if
    structured=connections==1;full=.true.
    if(structured)then
      select case(self%compute_full_tree)
      case('true');full=.true.
      case('false');full=.false.
      case('auto');full=threshold.or.self%n_clusters<max(100._dp,.02_dp*n)
      end select
    end if
    if(associated(self%metric_function).or.associated(self%metric_matrix_function))then
      if(structured)then
        call require(associated(self%metric_function),'structured agglomeration metric needs a two-vector callback')
      else
        call require(associated(self%metric_matrix_function),'unstructured agglomeration metric needs a matrix callback')
      end if
    end if
    requested=0;if(.not.full)requested=self%n_clusters
    distances=threshold.or.self%compute_distances
    if(self%linkage=='ward')then
      if(allocated(callback_graph%dense))then
        tree=ward_tree(x,callback_graph%dense,requested,distances)
      else if(allocated(callback_graph%sparse))then
        tree=ward_tree(x,callback_graph%sparse,requested,distances)
      else if(allocated(self%connectivity))then
        tree=ward_tree(x,self%connectivity,requested,distances)
      else if(allocated(self%connectivity_mask))then
        tree=ward_tree(x,self%connectivity_mask,requested,distances)
      else if(allocated(self%connectivity_csr))then
        tree=ward_tree(x,self%connectivity_csr,requested,distances)
      else
        tree=ward_tree(x,n_clusters=requested,return_distance=distances)
      end if
    else
      if(.not.structured.and.associated(self%metric_matrix_function))then
        tree=linkage_tree(x,n_clusters=requested,return_distance=distances,linkage=self%linkage, &
          metric_matrix_function=self%metric_matrix_function)
      else if(allocated(callback_graph%dense))then
        tree=linkage_tree(x,callback_graph%dense,requested,distances,self%linkage,self%metric,metric_function=self%metric_function)
      else if(allocated(callback_graph%sparse))then
        tree=linkage_tree(x,callback_graph%sparse,requested,distances,self%linkage,self%metric,metric_function=self%metric_function)
      else if(allocated(self%connectivity))then
        tree=linkage_tree(x,self%connectivity,requested,distances,self%linkage,self%metric,metric_function=self%metric_function)
      else if(allocated(self%connectivity_mask))then
        tree=linkage_tree(x,self%connectivity_mask,requested,distances,self%linkage,self%metric,metric_function=self%metric_function)
      else if(allocated(self%connectivity_csr))then
        tree=linkage_tree(x,self%connectivity_csr,requested,distances,self%linkage,self%metric,metric_function=self%metric_function)
      else
        tree=linkage_tree(x,n_clusters=requested,return_distance=distances,linkage=self%linkage,affinity=self%metric)
      end if
    end if
    clusters=self%n_clusters
    if(threshold)clusters=count(tree%distances>=self%distance_threshold)+1
    ! Cutting a full tree by splitting its newest roots retains its first n-k
    ! merges. A partial tree already contains exactly that prefix. Path
    ! compression yields O(n + number_of_merges) storage without leaf matrices.
    allocate(parent(n+size(tree%children,1)),root_labels(n+size(tree%children,1)))
    parent=[(i,i=1,size(parent))];root_labels=-1
    do k=1,n-clusters
      parent(tree%children(k,:))=n+k
    end do
    if(full)call agg_heap_roots(tree%children,n,clusters,root_labels)
    if(allocated(self%labels_))deallocate(self%labels_)
    allocate(self%labels_(n));total=0
    do i=1,n
      root=i
      do while(parent(root)/=root)
        root=parent(root)
      end do
      node=i
      do while(parent(node)/=node)
        next=parent(node);parent(node)=root;node=next
      end do
      if(full)then
        call require(root_labels(root)>=0,'agglomerative heap cut has an inconsistent root')
        self%labels_(i)=root_labels(root)
      else
        root_labels(root)=0;self%labels_(i)=root
      endif
    end do
    if(full)then
      total=count(root_labels>=0)
    else
      ! sklearn np.searchsorted(np.unique(heads), heads).
      do i=1,size(root_labels)
        if(root_labels(i)<0)cycle
        root_labels(i)=total;total=total+1
      enddo
      self%labels_=root_labels(self%labels_)
    endif
    call require(total==clusters,'agglomerative tree cut produced an inconsistent forest')
    self%children_=tree%children-1;self%distances_=tree%distances
    self%n_clusters_=clusters;self%n_leaves_=tree%n_leaves;self%n_features_in_=size(x,2)
    self%n_connected_components_=tree%n_connected_components
    self%compute_full_tree_=full;self%connectivity_completed_=tree%connectivity_completed
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end subroutine
  subroutine agg_heap_roots(children,n,clusters,root_labels)
    ! sklearn _hc_cut: heappush(child0), heappushpop(child1), then enumerate
    ! heap storage, not a sorted frontier. Positive IDs implement the negated
    ! Python min-heap as a max-heap with the same push/sift traversal.
    integer,intent(in)::children(:,:),n,clusters
    integer,intent(inout)::root_labels(:)
    integer::heap(clusters),used,i,node,value,pos,parent,child,start
    used=1;heap(1)=maxval(children(size(children,1),:))+1
    do i=1,clusters-1
      node=heap(1);value=children(node-n,1);used=used+1;pos=used
      do while(pos>1)
        parent=pos/2
        if(heap(parent)>=value)exit
        heap(pos)=heap(parent);pos=parent
      enddo
      heap(pos)=value
      value=children(node-n,2)
      if(heap(1)>value)then
        pos=1;start=1;child=2
        do while(child<=used)
          if(child<used)then
            if(heap(child)<heap(child+1))child=child+1
          endif
          heap(pos)=heap(child);pos=child;child=2*pos
        enddo
        heap(pos)=value
        do while(pos>start)
          parent=pos/2
          if(heap(parent)>=value)exit
          heap(pos)=heap(parent);pos=parent
        enddo
        heap(pos)=value
      endif
    enddo
    do i=1,used
      root_labels(heap(i))=i-1
    enddo
  end subroutine
  function agg_fit_predict(self,x) result(labels)
    class(agglomerative_clustering), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: labels(size(x,1))
    call self%fit(x); labels=self%labels_
  end function
  subroutine feature_agg_fit(self,x)
    class(feature_agglomeration), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(agglomerative_clustering) :: tree
    call check_x(x)
    call require(size(x,2)>=2,'FeatureAgglomeration needs at least two features')
    call feature_pooling_controls(self)
    tree%metric_function=>self%metric_function;tree%metric_matrix_function=>self%metric_matrix_function
    tree%connectivity_function=>self%connectivity_function
    tree%n_clusters=self%n_clusters; tree%linkage=self%linkage;tree%metric=self%metric
    tree%compute_full_tree=self%compute_full_tree;tree%compute_distances=self%compute_distances
    if(allocated(self%distance_threshold))tree%distance_threshold=self%distance_threshold
    if(allocated(self%connectivity))tree%connectivity=self%connectivity
    if(allocated(self%connectivity_mask))tree%connectivity_mask=self%connectivity_mask
    if(allocated(self%connectivity_csr))tree%connectivity_csr=self%connectivity_csr
    call tree%fit(transpose(x))
    self%labels_=tree%labels_; self%children_=tree%children_; self%distances_=tree%distances_
    self%n_clusters_=tree%n_clusters_; self%n_features_in_=size(x,2)
    self%n_leaves_=tree%n_leaves_; self%n_connected_components_=tree%n_connected_components_
    self%compute_full_tree_=tree%compute_full_tree_;self%connectivity_completed_=tree%connectivity_completed_
  end subroutine

  subroutine feature_pooling_controls(self)
    class(feature_agglomeration),intent(in)::self
    call require(self%pooling_func=='mean'.or.self%pooling_func=='median'.or.self%pooling_func=='max'.or. &
      self%pooling_func=='callable','unknown feature pooling function')
    if(self%pooling_func=='callable')call require(associated(self%pooling_function),'feature pooling callable is not associated')
  end subroutine

  function feature_agg_transform(self,x) result(z)
    class(feature_agglomeration), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:),values(:),group(:,:),pooled(:)
    integer,allocatable::columns(:)
    integer :: c,i,j,n
    logical::flags(size(ieee_all)),modes(size(ieee_all))
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    call require(allocated(self%labels_),'FeatureAgglomeration is not fitted'); call check_x(x)
    call require(size(x,2)==self%n_features_in_,'FeatureAgglomeration feature count mismatch')
    call feature_pooling_controls(self)
    allocate(z(size(x,1),self%n_clusters_))
    do c=0,self%n_clusters_-1
      n=count(self%labels_==c)
      if(self%pooling_func=='callable')then
        columns=pack([(j,j=1,size(x,2))],self%labels_==c);group=x(:,columns)
        pooled=self%pooling_function(group)
        call require(size(pooled)==size(x,1),'feature pooling callable result length differs from samples')
        z(:,c+1)=pooled
        cycle
      end if
      do i=1,size(x,1)
        values=pack(x(i,:),self%labels_==c)
        select case(self%pooling_func)
        case('mean')
          z(i,c+1)=0
          do j=1,n
            z(i,c+1)=z(i,c+1)+values(j)
          end do
          z(i,c+1)=z(i,c+1)/n
        case('max')
          z(i,c+1)=values(1)
          do j=2,n
            if(values(j)>=z(i,c+1))z(i,c+1)=values(j)
          end do
        case('median')
          values=values(argsort(values))
          if(mod(n,2)==1)then
            z(i,c+1)=0._dp+values((n+1)/2)
          else
            z(i,c+1)=((0._dp+values(n/2))+values(n/2+1))/2
          end if
        end select
      end do
    end do
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end function

  function feature_agg_inverse(self,z) result(x)
    class(feature_agglomeration), intent(in) :: self
    real(dp), intent(in) :: z(:,:)
    real(dp), allocatable :: x(:,:)
    call require(allocated(self%labels_),'FeatureAgglomeration is not fitted')
    call require(size(z,2)>=self%n_clusters_,'FeatureAgglomeration pooled width mismatch')
    x=z(:,self%labels_+1)
  end function

  function feature_agg_inverse_vector(self,z)result(x)
    class(feature_agglomeration),intent(in)::self
    real(dp),intent(in)::z(:)
    real(dp),allocatable::x(:)
    call require(allocated(self%labels_),'FeatureAgglomeration is not fitted')
    call require(size(z)>=self%n_clusters_,'FeatureAgglomeration pooled width mismatch')
    x=z(self%labels_+1)
  end function

  ! sklearn ClassNamePrefixFeaturesOutMixin: names depend on fitted output width.
  function feature_agg_names(self,input_features)result(names)
    class(feature_agglomeration),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    type(feature_string),allocatable::names(:)
    character(32)::suffix
    integer::i
    call require(allocated(self%labels_),'FeatureAgglomeration is not fitted')
    if(present(input_features))call require(size(input_features)==self%n_features_in_, &
      'FeatureAgglomeration input feature name count mismatch')
    allocate(names(self%n_clusters_))
    do i=1,size(names)
      write(suffix,'(i0)')i-1;names(i)%text='featureagglomeration'//trim(suffix)
    end do
  end function

  function feature_agg_fit_transform(self,x) result(z)
    class(feature_agglomeration), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: z(:,:)
    call self%fit(x); z=self%transform(x)
  end function

  ! Birch inherits sklearn ClassNamePrefixFeaturesOutMixin and TransformerMixin.
  ! Native dense/CSR composition bridges preserve the existing CF implementation.
  recursive subroutine birch_fit_data(self,x,feature_names)
    class(birch),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    if(present(feature_names))call require(size(feature_names)==size(x,2),'BIRCH feature name count mismatch')
    call self%fit(x)
  end subroutine
  recursive subroutine birch_fit_storage(self,x,feature_names)
    class(birch),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    call composition_validate(x)
    if(present(feature_names))call require(size(feature_names)==x%n_cols(),'BIRCH feature name count mismatch')
    if(allocated(x%dense))then
      call self%fit(x%dense)
    else
      call self%fit(x%sparse)
    end if
  end subroutine
  recursive function birch_fit_map_storage(self,x,feature_names)result(z)
    class(birch),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::z
    call self%fit_storage(x,feature_names);z=self%map_storage(x)
  end function
  recursive function birch_map_storage(self,x)result(z)
    class(birch),intent(in)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    call composition_validate(x)
    if(allocated(x%dense))then
      z%dense=self%transform(x%dense)
    else
      z%dense=self%transform(x%sparse)
    end if
  end function
  recursive function birch_component_labels(self,x)result(labels)
    class(birch),intent(in)::self
    type(composition_matrix),intent(in)::x
    integer,allocatable::labels(:)
    call composition_validate(x)
    if(allocated(x%dense))then
      labels=self%predict(x%dense)
    else
      labels=self%predict(x%sparse)
    end if
  end function
  recursive subroutine birch_constructor_reset(self)
    class(birch),intent(inout)::self
    type(birch)::fresh
    fresh%threshold=self%threshold;fresh%branching_factor=self%branching_factor
    fresh%n_clusters=self%n_clusters;fresh%compute_labels=self%compute_labels
    if(allocated(self%n_clusters_estimator))fresh%n_clusters_estimator=self%n_clusters_estimator%constructor_copy()
    select type(self)
    type is(birch);self=fresh
    class default;call require(.false.,'unsupported BIRCH subclass constructor reset')
    end select
  end subroutine
  recursive logical function birch_is_fitted(self)result(value)
    class(birch),intent(in)::self
    value=allocated(self%subcluster_centers_)
  end function
  recursive integer function birch_features(self)result(value)
    class(birch),intent(in)::self
    value=self%n_features_in_
  end function
  recursive logical function birch_supports(self,name)result(value)
    class(birch),intent(in)::self
    character(*),intent(in)::name
    value=.false.
    select case(name)
    case('fit','fit_transform','transform','get_feature_names_out','predict','component_predict','fit_predict')
      value=.true.
    end select
  end function
  recursive function birch_names(self,input_features)result(names)
    class(birch),intent(in)::self
    character(*),optional,intent(in)::input_features(:)
    type(feature_string),allocatable::names(:)
    integer::i
    character(32)::suffix
    call require(self%is_fitted(),'BIRCH is not fitted')
    if(present(input_features))call require(size(input_features)==self%n_features_in_,'BIRCH input feature name count mismatch')
    allocate(names(size(self%subcluster_centers_,1)))
    do i=1,size(names)
      write(suffix,'(i0)')i-1;names(i)%text='birch'//trim(suffix)
    end do
  end function
  recursive function birch_feature_names(self,input_features)result(names)
    class(birch),intent(in)::self
    type(feature_string),optional,intent(in)::input_features(:)
    type(feature_string),allocatable::names(:)
    if(present(input_features))call require(size(input_features)==self%n_features_in_,'BIRCH input feature name count mismatch')
    names=self%get_feature_names_out()
  end function

  recursive function birch_center_norms(centers)result(norms)
    ! NumPy 2.2.6 einsum two-lane float64 reduction, as used by row_norms.
    ! Copyright (c) 2011 Mark Wiebe, University of British Columbia; NumPy BSD notice applies.
    real(dp),intent(in)::centers(:,:)
    real(dp)::norms(size(centers,1)),a,b
    integer::i,j,n,whole
    n=size(centers,2);whole=n-mod(n,8)
    do j=1,size(centers,1)
      a=0;b=0
      do i=1,whole,8
        a=centers(j,i)**2+(centers(j,i+2)**2+(centers(j,i+4)**2+(centers(j,i+6)**2+a)))
        b=centers(j,i+1)**2+(centers(j,i+3)**2+(centers(j,i+5)**2+(centers(j,i+7)**2+b)))
      end do
      do i=whole+1,n,2
        a=a+centers(j,i)**2
        if(i+1<=n)b=b+centers(j,i+1)**2
      end do
      norms(j)=a+b
    end do
  end function

  recursive subroutine birch_controls(self)
    class(birch), intent(in) :: self
    call require(ieee_is_finite(self%threshold),'nonfinite BIRCH threshold')
    call require(self%threshold>0,'BIRCH threshold must be positive')
    call require(self%branching_factor>=2,'BIRCH branching_factor must be at least two')
    if(allocated(self%n_clusters_estimator))then
      call self%n_clusters_estimator%validate()
    else
      call require(self%n_clusters>=0,'BIRCH n_clusters must be nonnegative')
    end if
  end subroutine

  recursive integer function birch_new_node(self,leaf) result(id)
    class(birch), intent(inout) :: self
    logical, intent(in) :: leaf
    type(cf_node), allocatable :: grown(:)
    if(self%node_count==size(self%nodes)) then
      allocate(grown(2*size(self%nodes)))
      grown(:self%node_count)=self%nodes
      call move_alloc(grown,self%nodes)
    end if
    self%node_count=self%node_count+1; id=self%node_count
    self%nodes(id)%leaf=leaf
    allocate(self%nodes(id)%entries(self%fitted_branching+1))
  end function

  subroutine cf_add(target,source)
    type(cf_summary), intent(inout) :: target
    type(cf_summary), intent(in) :: source
    if(target%count==0) then
      target%linear_sum=source%linear_sum
    else
      target%linear_sum=target%linear_sum+source%linear_sum
    end if
    target%count=target%count+source%count
    target%squared_sum=target%squared_sum+source%squared_sum
    target%centroid=target%linear_sum/real(target%count,dp)
    target%norm=kernel_blas_inner_product(target%centroid,target%centroid)
  end subroutine

  subroutine cf_append(self,id,entry)
    class(birch), intent(inout) :: self
    integer, intent(in) :: id
    type(cf_summary), intent(in) :: entry
    integer :: k
    k=self%nodes(id)%used+1
    self%nodes(id)%entries(k)=entry; self%nodes(id)%used=k
  end subroutine

  recursive subroutine birch_split(self,id,left,right)
    class(birch), intent(inout) :: self
    integer, intent(in) :: id
    type(cf_summary), intent(out) :: left,right
    type(cf_node) :: old
    real(dp) :: distance,best,d1,d2
    real(dp),allocatable::centers(:,:),gram(:,:),distances(:,:),norms(:)
    integer :: i,j,a,b,other,n
    old=self%nodes(id); n=old%used
    allocate(centers(n,size(old%entries(1)%centroid)),distances(n,n))
    do i=1,n;centers(i,:)=old%entries(i)%centroid;end do
    allocate(gram(n,n));norms=birch_center_norms(centers)
    do i=1,n
      do j=1,n
        gram(i,j)=kernel_blas_dot(centers(i,:),centers(j,:),n,n,i,j)
      end do
    end do
    do i=1,n
      do j=1,n
        distances(i,j)=max(0._dp,(-2*gram(i,j)+norms(i))+norms(j))
      end do
      distances(i,i)=0
    end do
    best=-1; a=1; b=1
    ! Row-major argmax order matches numpy's first farthest pair.
    do i=1,n
      do j=1,n
        distance=distances(i,j)
        if(i==j) distance=0
        if(distance>best) then
          best=distance; a=i; b=j
        end if
      end do
    end do
    other=birch_new_node(self,old%leaf)
    self%nodes(id)%used=0
    if(old%leaf) then
      self%nodes(id)%next=other
      self%nodes(other)%previous=id; self%nodes(other)%next=old%next
      if(old%next/=0) self%nodes(old%next)%previous=other
    end if
    left%child=id; right%child=other
    do i=1,n
      d1=distances(a,i);d2=distances(b,i)
      if(i==a) d1=0
      if(i==b) d2=0
      if(d1<d2 .or. i==a) then
        call cf_append(self,id,old%entries(i)); call cf_add(left,old%entries(i))
      else
        call cf_append(self,other,old%entries(i)); call cf_add(right,old%entries(i))
      end if
    end do
  end subroutine

  recursive logical function birch_insert(self,id,entry) result(split)
    class(birch), intent(inout) :: self
    integer, intent(in) :: id
    type(cf_summary), intent(in) :: entry
    type(cf_summary) :: merged,left,right
    real(dp) :: best,distance,radius
    integer :: i,closest,child,n
    n=self%nodes(id)%used; split=.false.
    if(n==0) then
      call cf_append(self,id,entry); return
    end if
    best=huge(1._dp); closest=1
    do i=1,n
      distance=self%nodes(id)%entries(i)%norm- &
        2*kernel_blas_dot(self%nodes(id)%entries(i)%centroid,entry%centroid,n,1,i,1)
      if(distance<best) then
        best=distance; closest=i
      end if
    end do
    child=self%nodes(id)%entries(closest)%child
    if(child/=0) then
      if(birch_insert(self,child,entry)) then
        call birch_split(self,child,left,right)
        self%nodes(id)%entries(closest)=left; call cf_append(self,id,right)
      else
        call cf_add(self%nodes(id)%entries(closest),entry)
      end if
    else
      merged=self%nodes(id)%entries(closest); call cf_add(merged,entry)
      merged%centroid=(1._dp/real(merged%count,dp))*merged%linear_sum
      merged%norm=kernel_blas_inner_product(merged%centroid,merged%centroid)
      radius=merged%squared_sum/real(merged%count,dp)-merged%norm
      if(radius<=self%fitted_threshold**2) then
        self%nodes(id)%entries(closest)=merged
      else
        call cf_append(self,id,entry)
      end if
    end if
    split=self%nodes(id)%used>self%fitted_branching
  end function

  recursive subroutine birch_reset(self,p)
    class(birch),intent(inout)::self
    integer,intent(in)::p
    if(allocated(self%nodes))deallocate(self%nodes)
    allocate(self%nodes(8));self%node_count=0
    self%fitted_branching=self%branching_factor;self%fitted_threshold=self%threshold
    self%root=birch_new_node(self,.true.);self%first_leaf=self%root
    self%n_features_in_=p;self%n_samples_seen_=0
  end subroutine

  recursive subroutine birch_prepare(self,p)
    class(birch),intent(inout)::self
    integer,intent(in)::p
    call birch_controls(self)
    if(.not.allocated(self%nodes))call birch_reset(self,p)
    call require(self%branching_factor==self%fitted_branching.and. &
      self%threshold==self%fitted_threshold,'BIRCH tree controls changed: call fit to reset')
    call require(p==self%n_features_in_,'BIRCH feature count mismatch')
  end subroutine

  recursive subroutine birch_insert_row(self,row)
    class(birch),intent(inout)::self
    real(dp),intent(in)::row(:)
    type(cf_summary)::entry,left,right
    integer::new_root
    entry%count=1;entry%child=0;entry%linear_sum=row;entry%centroid=row
    entry%squared_sum=kernel_blas_inner_product(row,row);entry%norm=entry%squared_sum
    if(birch_insert(self,self%root,entry))then
      call birch_split(self,self%root,left,right)
      new_root=birch_new_node(self,.false.)
      call cf_append(self,new_root,left);call cf_append(self,new_root,right)
      self%root=new_root
    end if
  end subroutine

  recursive subroutine birch_fit(self,x)
    class(birch),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    call birch_controls(self);call check_x(x);call birch_reset(self,size(x,2))
    call self%partial_fit(x)
  end subroutine

  recursive subroutine birch_partial_fit(self,x)
    class(birch),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer::i
    call birch_controls(self)
    if(present(x))then
      call check_x(x);call birch_prepare(self,size(x,2))
      do i=1,size(x,1);call birch_insert_row(self,x(i,:));end do
      self%n_samples_seen_=self%n_samples_seen_+size(x,1)
    else
      call require(allocated(self%nodes),'BIRCH is not fitted')
      call birch_prepare(self,self%n_features_in_)
    end if
    call birch_global(self)
    if(present(x))then
      if(self%compute_labels)self%labels_=self%predict(x)
    end if
  end subroutine

  recursive subroutine birch_check_sparse(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'BIRCH CSR data must be nonempty')
    call require(all(ieee_is_finite(x%data)),'BIRCH CSR data must be finite')
  end subroutine

  recursive subroutine birch_fit_sparse(self,x)
    class(birch),intent(inout)::self
    type(csr_matrix),intent(in)::x
    call birch_controls(self);call birch_check_sparse(x);call birch_reset(self,x%n_cols)
    call self%partial_fit(x)
  end subroutine

  recursive subroutine birch_partial_sparse(self,x)
    class(birch),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp)::row(x%n_cols)
    integer::i,z
    call birch_check_sparse(x);call birch_prepare(self,x%n_cols)
    do i=1,x%n_rows
      row=0
      do z=x%indptr(i),x%indptr(i+1)-1
        ! sklearn _iterate_sparse_X assigns, rather than sums, repeated columns.
        row(x%indices(z))=x%data(z)
      end do
      call birch_insert_row(self,row)
    end do
    self%n_samples_seen_=self%n_samples_seen_+x%n_rows
    call birch_global(self)
    if(self%compute_labels)self%labels_=self%predict(x)
  end subroutine

  recursive subroutine birch_global(self)
    class(birch), intent(inout) :: self
    type(agglomerative_clustering) :: ward
    integer :: leaf,n,i,k
    n=0; leaf=self%first_leaf
    do while(leaf/=0)
      n=n+self%nodes(leaf)%used; leaf=self%nodes(leaf)%next
    end do
    if(allocated(self%subcluster_centers_)) deallocate(self%subcluster_centers_)
    allocate(self%subcluster_centers_(n,self%n_features_in_))
    leaf=self%first_leaf; k=0
    do while(leaf/=0)
      do i=1,self%nodes(leaf)%used
        k=k+1; self%subcluster_centers_(k,:)=self%nodes(leaf)%entries(i)%centroid
      end do
      leaf=self%nodes(leaf)%next
    end do
    if(allocated(self%n_clusters_estimator))then
      self%insufficient_subclusters_=.false.
      self%subcluster_labels_=self%n_clusters_estimator%fit_predict(self%subcluster_centers_)
      return
    end if
    self%insufficient_subclusters_=n<self%n_clusters
    if(self%n_clusters==0 .or. self%insufficient_subclusters_) then
      self%subcluster_labels_=[(i-1,i=1,n)]
    else
      ward%n_clusters=self%n_clusters; call ward%fit(self%subcluster_centers_)
      self%subcluster_labels_=ward%labels_
    end if
  end subroutine

  recursive function birch_predict(self,x) result(labels)
    class(birch), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: labels(:)
    real(dp), allocatable :: distance(:,:)
    call require(allocated(self%subcluster_centers_),'BIRCH is not fitted')
    call check_x(x); call require(size(x,2)==self%n_features_in_,'BIRCH feature count mismatch')
    distance=pairwise_distances(x,self%subcluster_centers_)
    labels=self%subcluster_labels_(minloc(distance,dim=2))
  end function

  recursive function birch_transform(self,x) result(distance)
    class(birch), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: distance(:,:)
    call require(allocated(self%subcluster_centers_),'BIRCH is not fitted')
    call check_x(x); call require(size(x,2)==self%n_features_in_,'BIRCH feature count mismatch')
    distance=pairwise_distances(x,self%subcluster_centers_)
  end function

  recursive subroutine birch_check_query_sparse(self,x)
    class(birch),intent(in)::self
    type(csr_matrix),intent(in)::x
    call require(allocated(self%subcluster_centers_),'BIRCH is not fitted')
    call birch_check_sparse(x)
    call require(x%n_cols==self%n_features_in_,'BIRCH feature count mismatch')
  end subroutine

  recursive function birch_predict_sparse(self,x)result(labels)
    class(birch),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::labels(:)
    real(dp),allocatable::norms(:)
    real(dp)::norm,product,distance,best
    integer::i,j,z,closest
    call birch_check_query_sparse(self,x)
    norms=birch_center_norms(self%subcluster_centers_);allocate(labels(x%n_rows))
    do i=1,x%n_rows
      norm=sum(x%data(x%indptr(i):x%indptr(i+1)-1)**2);best=huge(1._dp);closest=1
      do j=1,size(norms)
        product=0
        do z=x%indptr(i),x%indptr(i+1)-1
          product=product+x%data(z)*self%subcluster_centers_(j,x%indices(z))
        end do
        ! BIRCH's pairwise argmin clips full Euclidean distances before selection.
        ! Raw duplicate CSR rows can make several such distances exactly zero.
        distance=max(0._dp,norm-2*product+norms(j))
        if(distance<best)then
          best=distance;closest=j
        end if
      end do
      labels(i)=self%subcluster_labels_(closest)
    end do
  end function

  recursive function birch_transform_sparse(self,x)result(distance)
    class(birch),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::distance(:,:)
    call birch_check_query_sparse(self,x)
    distance=kmeans_distances(x,self%subcluster_centers_)
  end function

  recursive function birch_fit_predict_sparse(self,x)result(labels)
    class(birch),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::labels(:)
    call require(self%compute_labels,'BIRCH fit_predict requires compute_labels')
    call self%fit(x);labels=self%labels_
  end function

  recursive function birch_fit_transform_sparse(self,x)result(distance)
    class(birch),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::distance(:,:)
    call self%fit(x);distance=self%transform(x)
  end function

  recursive function birch_fit_predict(self,x) result(labels)
    class(birch), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: labels(:)
    call require(self%compute_labels,'BIRCH fit_predict requires compute_labels')
    call self%fit(x); labels=self%labels_
  end function

  recursive function birch_fit_transform(self,x) result(distance)
    class(birch), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: distance(:,:)
    call self%fit(x); distance=self%transform(x)
  end function
  subroutine spectral_fit_csc(self,x,random_state)
    class(spectral_clustering),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    call self%fit(csr_from_csc(x),random_state)
  end subroutine
  function spectral_fit_predict_csc(self,x,random_state)result(z)
    class(spectral_clustering),intent(inout)::self
    type(csc_matrix),intent(in)::x
    type(legacy_random_state),optional,intent(inout)::random_state
    integer,allocatable::z(:)
    z=self%fit_predict(csr_from_csc(x),random_state)
  end function
  function spectral_clustering_csc_function(adjacency,n_clusters,n_components,eigen_solver,random_state,n_init,eigen_tol,assign_labels)result(z)
    type(csc_matrix),intent(in)::adjacency
    integer,optional,intent(in)::n_clusters,n_components,n_init
    character(*),optional,intent(in)::eigen_solver,assign_labels
    real(dp),optional,intent(in)::eigen_tol
    integer,allocatable::z(:)
    integer,optional,intent(in)::random_state
    z=spectral_clustering(csr_from_csc(adjacency),n_clusters=n_clusters,n_components=n_components,eigen_solver=eigen_solver,random_state=random_state,n_init=n_init,eigen_tol=eigen_tol,assign_labels=assign_labels)
  end function
  function spectral_clustering_csc_stream(adjacency,random_state,n_clusters,n_components,eigen_solver,n_init,eigen_tol,assign_labels)result(z)
    type(csc_matrix),intent(in)::adjacency
    integer,optional,intent(in)::n_clusters,n_components,n_init
    character(*),optional,intent(in)::eigen_solver,assign_labels
    real(dp),optional,intent(in)::eigen_tol
    integer,allocatable::z(:)
    type(legacy_random_state),intent(inout)::random_state
    z=spectral_clustering(csr_from_csc(adjacency),n_clusters=n_clusters,n_components=n_components,eigen_solver=eigen_solver,random_state=random_state,n_init=n_init,eigen_tol=eigen_tol,assign_labels=assign_labels)
  end function
end module
