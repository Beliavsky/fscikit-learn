! sklearn 1.6.1 BisectingKMeans, weighted CSR/dense hierarchical clustering.
! Retained sklearn/SciPy BSD attribution; original typed storage adapters are MIT.
module sklearn_bisecting_kmeans
  use sklearn_common,only:dp,require,check_x
  use sklearn_sparse,only:csr_matrix
  use sklearn_legacy_rng,only:legacy_random_state
  use sklearn_kmeans_core,only:kmeans_initializer,kmeans_csr_initializer
  use sklearn_kmeans_seeding,only:kmeans_plusplus_state
  use sklearn_kmeans_core,only:kmeans_result,kmeans_labels,kmeans_distances,kmeans_inertia
  use sklearn_kmeans_core,only:kmeans_single_state,kmeans_random_state,kmeans_fixed_inertia
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  private
  public::bisecting_kmeans
  type :: cluster_data
    real(dp),allocatable::dense(:,:)
    type(csr_matrix),allocatable::sparse
    integer::n=0,p=0
  end type
  type :: cluster_node
    real(dp), allocatable :: center(:)
    integer, allocatable :: indices(:)
    real(dp) :: score=0
    integer :: left=0,right=0,label=-1
  end type
  type :: bisecting_kmeans
    integer :: n_clusters=8,n_init=1,max_iter=300,random_state=0,n_features_in_=0,node_count_=0
    character(24) :: init='random',bisecting_strategy='biggest_inertia',algorithm='lloyd'
    real(dp) :: tol=1.e-4_dp,inertia_=0
    procedure(kmeans_initializer),pointer,nopass::init_callback=>null()
    procedure(kmeans_csr_initializer),pointer,nopass::init_csr_callback=>null()
    logical :: converged_=.false.
    logical,private::sparse_fit_=.false.
    real(dp),allocatable,private::dense_mean_(:)
    real(dp), allocatable :: cluster_centers_(:,:),tree_centers_(:,:),tree_scores_(:)
    integer, allocatable :: labels_(:),children_(:,:),tree_leaf_labels_(:),tree_sample_counts_(:),n_iter_per_split_(:)
    real(dp), allocatable :: split_inertia_(:)
    logical, allocatable :: converged_per_split_(:)
  contains
    procedure,private::fit_dense=>fit,fit_sparse
    generic::fit=>fit_dense,fit_sparse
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
  function checked_weights(n,sample_weight) result(w)
    integer, intent(in) :: n
    real(dp), optional, intent(in) :: sample_weight(:)
    real(dp) :: w(n)
    w=1
    if(present(sample_weight)) then
      call require(size(sample_weight)==n,'BisectingKMeans sample weight shape mismatch')
      call require(all(ieee_is_finite(sample_weight)),'BisectingKMeans weights must be finite and nonnegative')
      call require(all(sample_weight>=0),'BisectingKMeans weights must be finite and nonnegative')
      w=sample_weight
    end if
    call require(ieee_is_finite(sum(w)),'BisectingKMeans total sample weight overflow')
  end function

  subroutine check_sparse(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'BisectingKMeans CSR data must be nonempty')
    call require(all(ieee_is_finite(x%data)),'BisectingKMeans CSR data must be finite')
  end subroutine
  function subset(x,ids)result(z)
    type(cluster_data),intent(in)::x
    integer,intent(in)::ids(:)
    type(cluster_data)::z
    integer::i,lo,hi,nz,used
    z%n=size(ids);z%p=x%p
    if(allocated(x%dense))then
      z%dense=x%dense(ids,:)
    else
      allocate(z%sparse);z%sparse%n_rows=z%n;z%sparse%n_cols=z%p;nz=0
      do i=1,z%n;nz=nz+x%sparse%indptr(ids(i)+1)-x%sparse%indptr(ids(i));end do
      allocate(z%sparse%indptr(z%n+1),z%sparse%data(nz),z%sparse%indices(nz))
      used=0;z%sparse%indptr(1)=1
      do i=1,z%n
        lo=x%sparse%indptr(ids(i));hi=x%sparse%indptr(ids(i)+1)-1;nz=hi-lo+1
        z%sparse%data(used+1:used+nz)=x%sparse%data(lo:hi)
        z%sparse%indices(used+1:used+nz)=x%sparse%indices(lo:hi)
        used=used+nz;z%sparse%indptr(i+1)=used+1
      end do
    end if
  end function
  function seed_centers(x,w,rng,method)result(centers)
    type(cluster_data),intent(in)::x
    real(dp),intent(in)::w(:)
    type(legacy_random_state),intent(inout)::rng
    character(*),intent(in)::method
    real(dp),allocatable::centers(:,:)
    if(allocated(x%dense))then
      if(method=='random')then
        centers=kmeans_random_state(x%dense,w,2,rng)
      else
        call kmeans_plusplus_state(x%dense,2,rng,centers,w)
      end if
    else
      if(method=='random')then
        centers=kmeans_random_state(x%sparse,w,2,rng)
      else
        call kmeans_plusplus_state(x%sparse,2,rng,centers,w)
      end if
    end if
  end function
  function run_split(x,w,centers,tol,limit,algorithm)result(result)
    type(cluster_data),intent(in)::x
    real(dp),intent(in)::w(:),centers(:,:),tol
    integer,intent(in)::limit
    character(*),intent(in)::algorithm
    type(kmeans_result)::result
    if(allocated(x%dense))then
      result=kmeans_single_state(x%dense,w,centers,limit,tol,algorithm)
    else
      result=kmeans_single_state(x%sparse,w,centers,limit,tol,algorithm)
    end if
  end function
  real(dp)function fixed_inertia(x,centers,labels,w,single_label)result(value)
    type(cluster_data),intent(in)::x
    real(dp),intent(in)::centers(:,:),w(:)
    integer,intent(in)::labels(:)
    integer,optional,intent(in)::single_label
    if(allocated(x%dense))then
      value=kmeans_fixed_inertia(x%dense,centers,labels,w,single_label)
    else
      value=kmeans_fixed_inertia(x%sparse,centers,labels,w,single_label)
    end if
  end function
  subroutine fit(self,x,sample_weight,random_state_stream)
    class(bisecting_kmeans),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    type(cluster_data)::z
    real(dp)::mean(size(x,2))
    call check_x(x)
    z%n=size(x,1);z%p=size(x,2);mean=sum(x,dim=1)/z%n;z%dense=x-spread(mean,1,z%n)
    self%dense_mean_=mean;self%sparse_fit_=.false.
    call fit_common(self,z,mean,sample_weight,random_state_stream)
  end subroutine
  subroutine fit_sparse(self,x,sample_weight,random_state_stream)
    class(bisecting_kmeans),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    type(cluster_data)::z
    call check_sparse(x);z%n=x%n_rows;z%p=x%n_cols;z%sparse=x;self%sparse_fit_=.true.
    call fit_common(self,z,spread(0._dp,1,z%p),sample_weight,random_state_stream)
  end subroutine
  subroutine fit_common(self,z,mean,sample_weight,random_state_stream)
    class(bisecting_kmeans),intent(inout)::self
    type(cluster_data),intent(in)::z
    real(dp),intent(in)::mean(:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    type(legacy_random_state)::rng
    type(cluster_node),allocatable::nodes(:)
    type(cluster_data)::part
    type(kmeans_result)::result
    real(dp)::weights(z%n),best_inertia,scores(2)
    real(dp),allocatable::centers(:,:),best_centers(:,:)
    integer,allocatable::leaves(:),indices(:),best_labels(:)
    integer::n,p,node,split,trial,j,k,i,next,label_count,selected,best_iterations,e
    logical::best_stopped
    n=z%n;p=z%p
    call require(self%n_clusters>=1.and.self%n_clusters<=n,'invalid BisectingKMeans n_clusters')
    call require(self%n_init>=1.and.self%max_iter>=1,'invalid BisectingKMeans iteration controls')
    call require(ieee_is_finite(self%tol),'BisectingKMeans tolerance must be finite and nonnegative')
    call require(self%tol>=0,'BisectingKMeans tolerance must be finite and nonnegative')
    call require(self%random_state>=0,'BisectingKMeans seed must be nonnegative')
    call require(self%init=='random'.or.self%init=='k-means++'.or.self%init=='callable','unknown BisectingKMeans initialization')
    if(self%init=='callable')then
      if(allocated(z%dense))then
        call require(associated(self%init_callback),'BisectingKMeans dense initializer callback is not associated')
      else
        call require(associated(self%init_csr_callback),'BisectingKMeans CSR initializer callback is not associated')
      end if
    end if
    call require(self%algorithm=='lloyd'.or.self%algorithm=='elkan','unknown BisectingKMeans algorithm')
    call require(self%bisecting_strategy=='biggest_inertia'.or.self%bisecting_strategy=='largest_cluster', &
      'unknown BisectingKMeans strategy')
    weights=checked_weights(n,sample_weight)
    allocate(nodes(2*self%n_clusters-1));nodes(1)%center=spread(0._dp,1,p)
    if(allocated(z%dense))then
      nodes(1)%center=sum(z%dense,dim=1)/n
    else
      do e=1,size(z%sparse%data)
        i=z%sparse%indices(e);nodes(1)%center(i)=nodes(1)%center(i)+z%sparse%data(e)/n
      end do
    end if
    nodes(1)%indices=[(i,i=1,n)]
    call rng%seed(self%random_state)
    if(present(random_state_stream))rng=random_state_stream
    self%n_iter_per_split_=spread(0,1,self%n_clusters-1);self%split_inertia_=spread(0._dp,1,self%n_clusters-1)
    self%converged_per_split_=spread(.false.,1,self%n_clusters-1);next=1
    do split=1,self%n_clusters-1
      leaves=leaf_order(1);selected=leaves(1)
      do j=2,size(leaves)
        if(nodes(leaves(j))%score>nodes(selected)%score)selected=leaves(j)
      end do
      indices=nodes(selected)%indices;part=subset(z,indices);best_inertia=huge(1._dp)
      do trial=1,self%n_init
        if(self%init=='callable')then
          if(allocated(part%dense))then
            centers=self%init_callback(part%dense,2,rng)
          else
            centers=self%init_csr_callback(part%sparse,2,rng)
          end if
          call check_x(centers)
          ! Source 1.6.1 incorrectly checks the final cluster count here.
          ! Each bisection requires two centers, including when n_clusters>2.
          call require(all(shape(centers)==[2,p]),'BisectingKMeans callback must return two centers with matching features')
        else
        centers=seed_centers(part,weights(indices),rng,self%init)
        end if
        result=run_split(part,weights(indices),centers,self%tol,self%max_iter,self%algorithm)
        if(trial==1.or.result%inertia<best_inertia*(1-1.e-6_dp))then
          best_inertia=result%inertia;best_labels=result%labels;best_centers=result%centers
          best_iterations=result%n_iter;best_stopped=result%converged
        end if
      end do
      if(self%bisecting_strategy=='largest_cluster')then
        scores=[real(count(best_labels==0),dp),real(count(best_labels==1),dp)]
      else
        do j=0,1;scores(j+1)=fixed_inertia(part,best_centers,best_labels,weights(indices),j);end do
      end if
      nodes(selected)%left=next+1;nodes(selected)%right=next+2
      do j=1,2
        node=next+j;nodes(node)%center=best_centers(j,:)
        nodes(node)%indices=pack(indices,best_labels==j-1);nodes(node)%score=scores(j)
      end do
      deallocate(nodes(selected)%indices);next=next+2
      self%n_iter_per_split_(split)=best_iterations;self%converged_per_split_(split)=best_stopped
      self%split_inertia_(split)=best_inertia
    end do
    self%node_count_=next; self%n_features_in_=p
    self%tree_centers_=spread(spread(0._dp,1,next),2,p); self%children_=spread(spread(0,1,next),2,2)
    self%tree_leaf_labels_=spread(-1,1,next); self%tree_scores_=spread(0._dp,1,next)
    self%tree_sample_counts_=spread(0,1,next)
    self%cluster_centers_=spread(spread(0._dp,1,self%n_clusters),2,p); self%labels_=spread(-1,1,n)
    leaves=leaf_order(1); label_count=0
    do j=1,size(leaves)
      node=leaves(j); self%cluster_centers_(j,:)=nodes(node)%center+mean
      self%labels_(nodes(node)%indices)=label_count; nodes(node)%label=label_count; label_count=label_count+1
    end do
    do node=next,1,-1
      self%tree_centers_(node,:)=nodes(node)%center+mean
      self%children_(node,:)=[nodes(node)%left,nodes(node)%right]
      self%tree_leaf_labels_(node)=nodes(node)%label; self%tree_scores_(node)=nodes(node)%score
      if(nodes(node)%left==0) then
        self%tree_sample_counts_(node)=size(nodes(node)%indices)
      else
        self%tree_sample_counts_(node)=self%tree_sample_counts_(nodes(node)%left)+ &
          self%tree_sample_counts_(nodes(node)%right)
      end if
    end do
    if(allocated(z%dense))then
      self%inertia_=kmeans_fixed_inertia(z%dense+spread(mean,1,n),self%cluster_centers_,self%labels_,weights)
    else
      self%inertia_=fixed_inertia(z,self%cluster_centers_,self%labels_,weights)
    end if
    self%converged_=all(self%converged_per_split_)
    if(present(random_state_stream))random_state_stream=rng
  contains
    recursive function leaf_order(node) result(order)
      integer, intent(in) :: node
      integer, allocatable :: order(:),left(:),right(:)
      if(nodes(node)%left==0) then
        order=[node]
      else
        left=leaf_order(nodes(node)%left); right=leaf_order(nodes(node)%right); order=[left,right]
      end if
    end function
  end subroutine
  subroutine check_query(self,x)
    class(bisecting_kmeans),intent(in)::self
    real(dp),intent(in)::x(:,:)
    call require(allocated(self%cluster_centers_),'BisectingKMeans is not fitted');call check_x(x)
    call require(size(x,2)==self%n_features_in_,'BisectingKMeans query feature count mismatch')
  end subroutine
  subroutine check_query_sparse(self,x)
    class(bisecting_kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    call require(allocated(self%cluster_centers_),'BisectingKMeans is not fitted');call check_sparse(x)
    call require(x%n_cols==self%n_features_in_,'BisectingKMeans query feature count mismatch')
  end subroutine
  recursive function tree_predict(self,x,node)result(labels)
    class(bisecting_kmeans),intent(in)::self
    type(cluster_data),intent(in)::x
    integer,intent(in)::node
    integer::labels(x%n)
    integer,allocatable::which(:),ids(:),child_labels(:)
    real(dp)::centers(2,x%p)
    type(cluster_data)::part
    integer::j,i
    if(x%n==0)return
    if(self%children_(node,1)==0)then
      labels=self%tree_leaf_labels_(node);return
    end if
    centers=self%tree_centers_(self%children_(node,:),:)
    if(self%sparse_fit_.and.allocated(self%dense_mean_))then
      ! sklearn 1.6.1 retains _X_mean after a dense-to-CSR refit.
      call require(size(self%dense_mean_)==x%p,'BisectingKMeans stale dense-refit mean feature mismatch')
      centers=centers+spread(self%dense_mean_,1,2)
    end if
    if(allocated(x%dense))then
      which=kmeans_labels(x%dense,centers)
    else
      which=kmeans_labels(x%sparse,centers)
    end if
    do j=0,1
      ids=pack([(i,i=1,x%n)],which==j);part=subset(x,ids)
      child_labels=tree_predict(self,part,self%children_(node,j+1));labels(ids)=child_labels
    end do
  end function
  function predict(self,x)result(labels)
    class(bisecting_kmeans),intent(in)::self
    real(dp),intent(in)::x(:,:)
    integer::labels(size(x,1))
    type(cluster_data)::q
    call check_query(self,x);q%n=size(x,1);q%p=size(x,2);q%dense=x;labels=tree_predict(self,q,1)
  end function
  function predict_sparse(self,x)result(labels)
    class(bisecting_kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer::labels(x%n_rows)
    type(cluster_data)::q
    call check_query_sparse(self,x);q%n=x%n_rows;q%p=x%n_cols;q%sparse=x;labels=tree_predict(self,q,1)
  end function
  function transform(self,x)result(values)
    class(bisecting_kmeans),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    call check_query(self,x);values=kmeans_distances(x,self%cluster_centers_)
  end function
  function transform_sparse(self,x)result(values)
    class(bisecting_kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::values(:,:)
    call check_query_sparse(self,x);values=kmeans_distances(x,self%cluster_centers_)
  end function
  real(dp)function score(self,x,sample_weight)result(value)
    class(bisecting_kmeans),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    call check_query(self,x);value=-kmeans_inertia(x,self%cluster_centers_,checked_weights(size(x,1),sample_weight))
  end function
  real(dp)function score_sparse(self,x,sample_weight)result(value)
    class(bisecting_kmeans),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    call check_query_sparse(self,x);value=-kmeans_inertia(x,self%cluster_centers_,checked_weights(x%n_rows,sample_weight))
  end function
  function fit_predict(self,x,sample_weight,random_state_stream)result(labels)
    class(bisecting_kmeans),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    integer::labels(size(x,1))
    call self%fit(x,sample_weight,random_state_stream);labels=self%labels_
  end function
  function fit_predict_sparse(self,x,sample_weight,random_state_stream)result(labels)
    class(bisecting_kmeans),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    integer::labels(x%n_rows)
    call self%fit(x,sample_weight,random_state_stream);labels=self%labels_
  end function
  function fit_transform(self,x,sample_weight,random_state_stream)result(values)
    class(bisecting_kmeans),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    real(dp),allocatable::values(:,:)
    call self%fit(x,sample_weight,random_state_stream);values=self%transform(x)
  end function
  function fit_transform_sparse(self,x,sample_weight,random_state_stream)result(values)
    class(bisecting_kmeans),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,intent(inout)::random_state_stream
    real(dp),allocatable::values(:,:)
    call self%fit(x,sample_weight,random_state_stream);values=self%transform(x)
  end function
end module
