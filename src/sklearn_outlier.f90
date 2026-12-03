! sklearn 1.6.1 neighbors/_lof.py and validated neighbor query dispatch.
! Retained BSD attribution: THIRD_PARTY_NOTICES.md. Native storage adapters: MIT.
module sklearn_outlier
  use sklearn_common
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use sklearn_boosting_loss,only:boosting_sum,boosting_quantile
  use sklearn_sparse,only:csr_matrix
  use sklearn_neighbor_query,only:neighbor_query_state
  use sklearn_neighbor_sparse_query,only:sparse_neighbor_controls,sparse_kneighbors,sparse_training_kneighbors
  use sklearn_neighbor_functions,only:sort_graph_by_row_values
  implicit none
  private
  public :: local_outlier_factor
  type :: local_outlier_factor
    integer :: n_neighbors=20,n_neighbors_=0,leaf_size=30
    integer :: n_features_in_=0,n_samples_fit_=0
    real(dp) :: contamination=-1,p=2,offset_=-1.5_dp
    character(16) :: metric='minkowski',algorithm='auto',fit_method_='brute'
    logical :: novelty=.false.
    real(dp), allocatable :: x_(:,:),negative_outlier_factor_(:),lrd_(:),k_distance_(:)
    type(csr_matrix),allocatable,private :: sparse_x_
    type(neighbor_query_state),private :: query_
    character(16),private :: metric_='minkowski'
    real(dp),private :: p_=2
  contains
    procedure,private :: lof_fit,lof_fit_sparse
    generic :: fit=>lof_fit,lof_fit_sparse
    procedure,private :: lof_fit_predict,lof_fit_predict_sparse
    generic :: fit_predict=>lof_fit_predict,lof_fit_predict_sparse
    procedure,private :: lof_samples,lof_samples_sparse
    generic :: score_samples=>lof_samples,lof_samples_sparse
    procedure,private :: lof_decision,lof_decision_sparse
    generic :: decision_function=>lof_decision,lof_decision_sparse
    procedure,private :: lof_predict,lof_predict_sparse
    generic :: predict=>lof_predict,lof_predict_sparse
  end type
contains
  subroutine controls(self,n)
    class(local_outlier_factor),intent(inout)::self
    integer,intent(in)::n
    call require(n>1,'LOF requires at least two samples')
    call require(self%n_neighbors>0,'LOF n_neighbors must be positive')
    call require(ieee_is_finite(self%contamination),'LOF contamination must be finite')
    call require(self%contamination==-1.or.(self%contamination>0.and.self%contamination<=0.5_dp), &
      'LOF contamination must be -1 (auto) or in (0,0.5]')
    self%n_neighbors_=min(self%n_neighbors,n-1)
  end subroutine
  subroutine lof_fit(self,x)
    class(local_outlier_factor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call check_x(x);call controls(self,size(x,1))
    call self%query_%fit(x,self%metric,self%p,self%algorithm,self%leaf_size,self%n_neighbors)
    if(allocated(self%sparse_x_))deallocate(self%sparse_x_)
    self%x_=x;self%metric_=self%metric;self%p_=self%p
    if(self%metric=='minkowski')then
      if(self%p==1)self%metric_='manhattan'
      if(self%p==2)self%metric_='euclidean'
      if(.not.ieee_is_finite(self%p))self%metric_='chebyshev'
    end if
    self%n_features_in_=size(x,2);self%n_samples_fit_=size(x,1)
    self%fit_method_=self%query_%fit_method()
    call self%query_%kneighbors(self%x_,distances=distances,indices=indices,n_neighbors=self%n_neighbors_)
    call finish_fit(self,distances,indices)
  end subroutine
  subroutine lof_fit_sparse(self,x)
    class(local_outlier_factor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    character(16)::effective
    call sparse_neighbor_controls(x,self%metric,self%p,self%algorithm,self%leaf_size,self%n_neighbors,0._dp,effective)
    call controls(self,x%n_rows)
    if(allocated(self%x_))deallocate(self%x_)
    self%sparse_x_=x
    if(effective=='precomputed')self%sparse_x_=sort_graph_by_row_values(self%sparse_x_,copy=.true.,warn_when_not_sorted=.false.)
    self%metric_=effective;self%p_=self%p
    self%n_features_in_=x%n_cols;self%n_samples_fit_=x%n_rows;self%fit_method_='brute'
    call sparse_training_kneighbors(self%sparse_x_,distances,indices,self%n_neighbors_,self%metric_,.false.,self%p_)
    call finish_fit(self,distances,indices)
  end subroutine
  subroutine finish_fit(self,distances,indices)
    class(local_outlier_factor),intent(inout)::self
    real(dp),intent(in)::distances(:,:)
    integer,intent(in)::indices(:,:)
    integer::i,n,k
    n=size(distances,1);k=self%n_neighbors_
    self%k_distance_=distances(:,k)
    self%lrd_=reachability(self,distances,indices)
    self%negative_outlier_factor_=self%lrd_
    do i=1,n
      self%negative_outlier_factor_(i)=-boosting_sum(self%lrd_(indices(i,:))/self%lrd_(i))/k
    end do
    self%offset_=-1.5_dp
    if(self%contamination/=-1) then
      self%offset_=boosting_quantile(self%negative_outlier_factor_,spread(1._dp,1,n),self%contamination,.false.)
    end if
  end subroutine
  function reachability(self,distances,indices)result(lrd)
    class(local_outlier_factor),intent(in)::self
    real(dp),intent(in)::distances(:,:)
    integer,intent(in)::indices(:,:)
    real(dp)::lrd(size(distances,1))
    integer::i
    do i=1,size(lrd)
      lrd(i)=1/(boosting_sum(max(distances(i,:),self%k_distance_(indices(i,:))))/self%n_neighbors_+1.e-10_dp)
    end do
  end function
  function lof_fit_predict(self,x) result(labels)
    class(local_outlier_factor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: labels(size(x,1))
    call require(.not.self%novelty,'LOF fit_predict requires novelty=false')
    call self%fit(x);labels=merge(1,-1,self%negative_outlier_factor_>=self%offset_)
  end function
  function lof_fit_predict_sparse(self,x) result(labels)
    class(local_outlier_factor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer::labels(x%n_rows)
    call require(.not.self%novelty,'LOF fit_predict requires novelty=false')
    call self%fit(x);labels=merge(1,-1,self%negative_outlier_factor_>=self%offset_)
  end function
  subroutine check_query(self)
    class(local_outlier_factor),intent(in)::self
    call require(allocated(self%x_).or.allocated(self%sparse_x_),'local_outlier_factor is not fitted')
    call require(self%novelty,'LOF query scoring requires novelty=true')
  end subroutine
  function query_scores(self,distances,indices)result(scores)
    class(local_outlier_factor),intent(in)::self
    real(dp),intent(in)::distances(:,:)
    integer,intent(in)::indices(:,:)
    real(dp)::scores(size(distances,1)),lrd(size(distances,1))
    integer::i
    lrd=reachability(self,distances,indices)
    do i=1,size(scores)
      scores(i)=-boosting_sum(self%lrd_(indices(i,:))/lrd(i))/self%n_neighbors_
    end do
  end function
  function lof_samples(self,x) result(scores)
    class(local_outlier_factor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: scores(size(x,1))
    real(dp), allocatable :: distances(:,:)
    integer, allocatable :: indices(:,:)
    call check_query(self)
    if(allocated(self%sparse_x_))then
      call sparse_kneighbors(self%sparse_x_,x,distances,indices,self%n_neighbors_,self%metric_,self%p_)
    else
      call self%query_%kneighbors(self%x_,x,distances,indices,self%n_neighbors_)
    end if
    scores=query_scores(self,distances,indices)
  end function
  function lof_samples_sparse(self,x)result(scores)
    class(local_outlier_factor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::scores(x%n_rows)
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    type(csr_matrix)::training
    call check_query(self)
    if(allocated(self%sparse_x_))then
      training=self%sparse_x_
      call sparse_kneighbors(training,x,distances,indices,self%n_neighbors_,self%metric_,self%p_)
    else
      call require(self%fit_method_=='brute','tree neighbor queries require dense input')
      call sparse_kneighbors(self%x_,x,distances,indices,self%n_neighbors_,self%metric_,self%p_)
    end if
    scores=query_scores(self,distances,indices)
  end function
  function lof_decision(self,x) result(scores)
    class(local_outlier_factor), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: scores(size(x,1))
    scores=self%score_samples(x)-self%offset_
  end function
  function lof_decision_sparse(self,x)result(scores)
    class(local_outlier_factor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::scores(x%n_rows)
    scores=self%score_samples(x)-self%offset_
  end function
  function lof_predict(self,x) result(labels)
    class(local_outlier_factor), intent(in) :: self
    real(dp), optional,intent(in) :: x(:,:)
    integer,allocatable :: labels(:)
    call check_query(self)
    if(present(x))then
      labels=merge(1,-1,self%decision_function(x)>=0)
    else
      labels=merge(1,-1,self%negative_outlier_factor_>=self%offset_)
    end if
  end function
  function lof_predict_sparse(self,x)result(labels)
    class(local_outlier_factor),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer::labels(x%n_rows)
    labels=merge(1,-1,self%decision_function(x)>=0)
  end function
end module
