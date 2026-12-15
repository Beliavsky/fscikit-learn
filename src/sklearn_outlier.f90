! sklearn 1.6.1 neighbors/_lof.py and validated neighbor query dispatch.
! Retained BSD attribution: THIRD_PARTY_NOTICES.md. Native storage adapters: MIT.
module sklearn_outlier
  use,intrinsic::iso_fortran_env,only:int64
  use sklearn_common
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan,ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions
  use sklearn_boosting_loss,only:boosting_sum,boosting_quantile
  use sklearn_sparse,only:csr_matrix
  use sklearn_neighbor_query,only:neighbor_query_state,check_neighbor_x
  use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
  use sklearn_distance_metrics,only:distance_metric
  use sklearn_neighbor_sparse_query,only:sparse_neighbor_controls,sparse_kneighbors,sparse_training_kneighbors
  use sklearn_neighbor_functions,only:sort_graph_by_row_values
  implicit none
  private
  public :: local_outlier_factor
  type :: local_outlier_factor
    type(neighbor_metric_parameters)::metric_params
    type(distance_metric),allocatable::metric_object
    type(neighbor_metric_parameters),private::metric_params_
    type(distance_metric),allocatable,private::metric_object_
    real(dp),allocatable::distances_fit_X_(:,:)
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
    procedure,private::lof_neighbors,lof_neighbors_sparse
    generic::kneighbors=>lof_neighbors,lof_neighbors_sparse
    procedure,private::lof_neighbors_mutable,lof_neighbors_sparse_mutable
    generic::kneighbors_mutable=>lof_neighbors_mutable,lof_neighbors_sparse_mutable
    procedure,private::lof_graph,lof_graph_sparse
    generic::kneighbors_graph=>lof_graph,lof_graph_sparse
    procedure,private::lof_graph_mutable,lof_graph_sparse_mutable
    generic::kneighbors_graph_mutable=>lof_graph_mutable,lof_graph_sparse_mutable
    procedure,private::lof_samples_mutable,lof_samples_sparse_mutable
    generic::score_samples_mutable=>lof_samples_mutable,lof_samples_sparse_mutable
    procedure,private::lof_decision_mutable,lof_decision_sparse_mutable
    generic::decision_function_mutable=>lof_decision_mutable,lof_decision_sparse_mutable
    procedure,private::lof_predict_mutable,lof_predict_sparse_mutable
    generic::predict_mutable=>lof_predict_mutable,lof_predict_sparse_mutable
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
    class(local_outlier_factor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    character(16)::effective
    real(dp)::power
    call check_neighbor_x(x,validation_metric(self));call controls(self,size(x,1))
    call self%query_%fit(x,self%metric,self%p,self%algorithm,self%leaf_size,self%n_neighbors, &
      metric_object=self%metric_object,metric_params=self%metric_params)
    if(allocated(self%sparse_x_))deallocate(self%sparse_x_)
    call metric_snapshot(self,effective,power)
    self%x_=x;self%metric_=effective;self%p_=power
    self%n_features_in_=size(x,2);self%n_samples_fit_=size(x,1)
    self%fit_method_=self%query_%fit_method()
    call self%kneighbors_mutable(distances=distances,indices=indices,n_neighbors=self%n_neighbors_)
    call finish_fit(self,distances,indices)
  end subroutine
  subroutine metric_snapshot(self,effective,power)
    class(local_outlier_factor),intent(inout)::self
    character(*),intent(out)::effective
    real(dp),intent(out)::power
    self%metric_params_=neighbor_metric_parameters()
    if(allocated(self%metric_object_))deallocate(self%metric_object_)
    if(allocated(self%metric_object))then
      allocate(self%metric_object_,source=self%metric_object%parameter_copy())
      effective='__object__';power=self%p
    else
      call self%metric_params%resolve(self%metric,self%p,effective,power,self%metric_params_)
    end if
  end subroutine
  function validation_metric(self)result(metric)
    class(local_outlier_factor),intent(in)::self
    character(16)::metric
    metric=self%metric;if(allocated(self%metric_object))metric='__object__'
  end function
  subroutine lof_fit_sparse(self,x)
    class(local_outlier_factor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    character(16)::effective,checked
    real(dp)::power
    type(neighbor_query_state)::empty_query
    call metric_snapshot(self,effective,power)
    if(allocated(self%metric_object_))then
      call sparse_neighbor_controls(x,'euclidean',self%p,self%algorithm,self%leaf_size,self%n_neighbors,0._dp,checked)
      call self%query_%fit_csr(x,self%metric_object_)
    else
      if(self%metric=='minkowski')call require(.not.allocated(self%metric_params%w),'unsupported sparse weighted Minkowski metric')
      call sparse_neighbor_controls(x,effective,power,self%algorithm,self%leaf_size,self%n_neighbors,0._dp,checked)
      self%query_=empty_query;effective=checked
    end if
    call controls(self,x%n_rows)
    if(allocated(self%x_))deallocate(self%x_)
    self%sparse_x_=x
    if(effective=='precomputed')self%sparse_x_=sort_graph_by_row_values(self%sparse_x_,copy=.true.,warn_when_not_sorted=.false.)
    self%metric_=effective;self%p_=power
    self%n_features_in_=x%n_cols;self%n_samples_fit_=x%n_rows;self%fit_method_='brute'
    call self%kneighbors_mutable(distances=distances,indices=indices,n_neighbors=self%n_neighbors_)
    call finish_fit(self,distances,indices)
  end subroutine
  subroutine finish_fit(self,distances,indices)
    class(local_outlier_factor),intent(inout)::self
    real(dp),intent(in)::distances(:,:)
    integer,intent(in)::indices(:,:)
    integer::i,n,k
    logical::modes(size(ieee_all)),flags(size(ieee_all))
    call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
    call ieee_set_halting_mode(ieee_all,.false.)
    n=size(distances,1);k=self%n_neighbors_
    self%distances_fit_X_=distances
    self%k_distance_=distances(:,k)
    self%lrd_=reachability(self,distances,indices)
    self%negative_outlier_factor_=self%lrd_
    do i=1,n
      self%negative_outlier_factor_(i)=-boosting_sum(self%lrd_(indices(i,:))/self%lrd_(i))/k
    end do
    self%offset_=-1.5_dp
    if(self%contamination/=-1) then
      if(any(ieee_is_nan(self%negative_outlier_factor_)))then
        self%offset_=ieee_value(0._dp,ieee_quiet_nan)
      else
        self%offset_=boosting_quantile(self%negative_outlier_factor_,spread(1._dp,1,n),self%contamination,.false.)
      end if
    end if
    call ieee_set_flag(ieee_all,flags);call ieee_set_halting_mode(ieee_all,modes)
  end subroutine
  function reachability(self,distances,indices)result(lrd)
    class(local_outlier_factor),intent(in)::self
    real(dp),intent(in)::distances(:,:)
    integer,intent(in)::indices(:,:)
    real(dp)::lrd(size(distances,1)),reach(size(distances,2))
    integer::i
    do i=1,size(lrd)
      reach=max(distances(i,:),self%k_distance_(indices(i,:)))
      where(ieee_is_nan(distances(i,:)).or.ieee_is_nan(self%k_distance_(indices(i,:))))reach=ieee_value(0._dp,ieee_quiet_nan)
      lrd(i)=1/(boosting_sum(reach)/self%n_neighbors_+1.e-10_dp)
    end do
  end function
  function lof_fit_predict(self,x) result(labels)
    class(local_outlier_factor), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: labels(size(x,1))
    call require(.not.self%novelty,'LOF fit_predict requires novelty=false')
    call self%fit(x);labels=outlier_labels(self%negative_outlier_factor_,self%offset_)
  end function
  function lof_fit_predict_sparse(self,x) result(labels)
    class(local_outlier_factor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer::labels(x%n_rows)
    call require(.not.self%novelty,'LOF fit_predict requires novelty=false')
    call self%fit(x);labels=outlier_labels(self%negative_outlier_factor_,self%offset_)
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
    logical::modes(size(ieee_all)),flags(size(ieee_all))
    call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
    call ieee_set_halting_mode(ieee_all,.false.)
    lrd=reachability(self,distances,indices)
    do i=1,size(scores)
      scores(i)=-boosting_sum(self%lrd_(indices(i,:))/lrd(i))/self%n_neighbors_
    end do
    call ieee_set_flag(ieee_all,flags);call ieee_set_halting_mode(ieee_all,modes)
  end function
  function lof_samples(self,x)result(scores)
    class(local_outlier_factor),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp)::scores(size(x,1))
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call check_query(self);call check_x(x)
    call self%kneighbors(x,distances,indices,self%n_neighbors_)
    scores=query_scores(self,distances,indices)
  end function
  function lof_samples_sparse(self,x)result(scores)
    class(local_outlier_factor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::scores(x%n_rows)
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call check_query(self)
    call self%kneighbors(x,distances,indices,self%n_neighbors_)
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
      labels=outlier_labels(self%decision_function(x),0._dp)
    else
      labels=outlier_labels(self%negative_outlier_factor_,self%offset_)
    end if
  end function
  function lof_predict_sparse(self,x)result(labels)
    class(local_outlier_factor),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer::labels(x%n_rows)
    labels=outlier_labels(self%decision_function(x),0._dp)
  end function
  function outlier_labels(scores,threshold)result(labels)
    real(dp),intent(in)::scores(:),threshold
    integer::labels(size(scores))
    logical::modes(size(ieee_all)),flags(size(ieee_all))
    call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
    call ieee_set_halting_mode(ieee_all,.false.)
    labels=1;where(scores<threshold)labels=-1
    call ieee_set_flag(ieee_all,flags);call ieee_set_halting_mode(ieee_all,modes)
  end function
  function sparse_metric(self)result(metric)
    class(local_outlier_factor),intent(in)::self
    character(16)::metric
    metric=self%metric_
    if(metric=='p')metric='minkowski'
    if(metric=='infinity')metric='chebyshev'
  end function
  subroutine check_sparse_params(self)
    class(local_outlier_factor),intent(in)::self
    if(self%metric_=='euclidean')return
    call require(.not.self%metric_params_%configured(),'unsupported sparse named metric parameters')
  end subroutine
  subroutine query_dense(self,x,distances,indices,n_neighbors,metric_state)
    class(local_outlier_factor),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    type(distance_metric),optional,intent(inout)::metric_state
    integer::k
    call require(allocated(self%x_).or.allocated(self%sparse_x_),'local_outlier_factor is not fitted')
    if(present(x))call check_neighbor_x(x,validation_metric(self))
    k=self%n_neighbors;if(present(n_neighbors))k=n_neighbors
    if(allocated(self%sparse_x_))then
      if(allocated(self%metric_object_))then
        call self%query_%kneighbors_from_csr(self%sparse_x_,x,distances,indices,k,metric_state=metric_state)
      else
        call check_sparse_params(self)
        call sparse_kneighbors(self%sparse_x_,x,distances,indices,k,sparse_metric(self),self%p_)
      end if
    else
      call self%query_%kneighbors(self%x_,x,distances,indices,k,allow_nan=.true.,metric_state=metric_state)
    end if
  end subroutine
  subroutine query_sparse(self,x,distances,indices,n_neighbors,metric_state)
    class(local_outlier_factor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    type(distance_metric),optional,intent(inout)::metric_state
    type(csr_matrix)::training
    integer::k
    call require(allocated(self%x_).or.allocated(self%sparse_x_),'local_outlier_factor is not fitted')
    k=self%n_neighbors;if(present(n_neighbors))k=n_neighbors
    if(allocated(self%sparse_x_))then
      if(allocated(self%metric_object_))then
        call self%query_%kneighbors_from_csr(self%sparse_x_,distances=distances,indices=indices,n_neighbors=k,x_csr=x,metric_state=metric_state)
      else
        call check_sparse_params(self);training=self%sparse_x_
        call sparse_kneighbors(training,x,distances,indices,k,sparse_metric(self),self%p_)
      end if
    else
      call require(self%fit_method_=='brute','tree neighbor queries require dense input')
      if(allocated(self%metric_object_).or.self%query_%uses_metric_parameters())then
        call self%query_%kneighbors_csr(self%x_,x,distances,indices,k,metric_state=metric_state)
      else
        call sparse_kneighbors(self%x_,x,distances,indices,k,sparse_metric(self),self%p_)
      end if
    end if
  end subroutine
  subroutine lof_neighbors(self,x,distances,indices,n_neighbors)
    class(local_outlier_factor),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    type(distance_metric),allocatable::working
    if(allocated(self%metric_object_))allocate(working,source=self%metric_object_)
    call query_dense(self,x,distances,indices,n_neighbors,working)
  end subroutine
  subroutine lof_neighbors_sparse(self,x,distances,indices,n_neighbors)
    class(local_outlier_factor),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    type(distance_metric),allocatable::working
    if(allocated(self%metric_object_))allocate(working,source=self%metric_object_)
    call query_sparse(self,x,distances,indices,n_neighbors,working)
  end subroutine
  subroutine lof_neighbors_mutable(self,x,distances,indices,n_neighbors)
    class(local_outlier_factor),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    type(distance_metric),allocatable::working
    if(allocated(self%metric_object_))allocate(working,source=self%metric_object_)
    call query_dense(self,x,distances,indices,n_neighbors,working)
    if(allocated(working))self%metric_object_=working
  end subroutine
  subroutine lof_neighbors_sparse_mutable(self,x,distances,indices,n_neighbors)
    class(local_outlier_factor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable,intent(out)::distances(:,:)
    integer,allocatable,intent(out)::indices(:,:)
    integer,optional,intent(in)::n_neighbors
    type(distance_metric),allocatable::working
    if(allocated(self%metric_object_))allocate(working,source=self%metric_object_)
    call query_sparse(self,x,distances,indices,n_neighbors,working)
    if(allocated(working))self%metric_object_=working
  end subroutine
  function knn_graph(distances,indices,n,mode)result(graph)
    real(dp),intent(in)::distances(:,:)
    integer,intent(in)::indices(:,:),n
    character(*),optional,intent(in)::mode
    type(csr_matrix)::graph
    character(16)::kind
    integer::m,k,i
    kind='connectivity';if(present(mode))kind=mode
    call require(kind=='connectivity'.or.kind=='distance','unknown graph mode')
    m=size(distances,1);k=size(distances,2)
    call require(int(m,int64)*k<huge(1),'neighbor graph exceeds integer capacity')
    call require(all(indices>=1).and.all(indices<=n),'neighbor graph contains missing neighbor indices')
    graph%n_rows=m;graph%n_cols=n;graph%indptr=[(1+i*k,i=0,m)]
    graph%indices=reshape(transpose(indices),[m*k]);graph%data=reshape(transpose(distances),[m*k])
    if(kind=='connectivity')graph%data=1
  end function
  function lof_graph(self,x,n_neighbors,mode)result(graph)
    class(local_outlier_factor),intent(in)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,optional,intent(in)::n_neighbors
    character(*),optional,intent(in)::mode
    type(csr_matrix)::graph
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call self%kneighbors(x,distances,indices,n_neighbors)
    graph=knn_graph(distances,indices,self%n_samples_fit_,mode)
  end function
  function lof_graph_sparse(self,x,n_neighbors,mode)result(graph)
    class(local_outlier_factor),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,optional,intent(in)::n_neighbors
    character(*),optional,intent(in)::mode
    type(csr_matrix)::graph
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call self%kneighbors(x,distances,indices,n_neighbors)
    graph=knn_graph(distances,indices,self%n_samples_fit_,mode)
  end function
  function lof_graph_mutable(self,x,n_neighbors,mode)result(graph)
    class(local_outlier_factor),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,optional,intent(in)::n_neighbors
    character(*),optional,intent(in)::mode
    type(csr_matrix)::graph
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call self%kneighbors_mutable(x,distances,indices,n_neighbors)
    graph=knn_graph(distances,indices,self%n_samples_fit_,mode)
  end function
  function lof_graph_sparse_mutable(self,x,n_neighbors,mode)result(graph)
    class(local_outlier_factor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer,optional,intent(in)::n_neighbors
    character(*),optional,intent(in)::mode
    type(csr_matrix)::graph
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call self%kneighbors_mutable(x,distances,indices,n_neighbors)
    graph=knn_graph(distances,indices,self%n_samples_fit_,mode)
  end function
  function lof_samples_mutable(self,x)result(scores)
    class(local_outlier_factor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp)::scores(size(x,1))
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call check_query(self);call check_x(x)
    call self%kneighbors_mutable(x,distances,indices,self%n_neighbors_)
    scores=query_scores(self,distances,indices)
  end function
  function lof_samples_sparse_mutable(self,x)result(scores)
    class(local_outlier_factor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp)::scores(x%n_rows)
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    call check_query(self)
    call self%kneighbors_mutable(x,distances,indices,self%n_neighbors_)
    scores=query_scores(self,distances,indices)
  end function
  function lof_decision_mutable(self,x)result(scores)
    class(local_outlier_factor),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp)::scores(size(x,1))
    scores=self%score_samples_mutable(x)-self%offset_
  end function
  function lof_decision_sparse_mutable(self,x)result(scores)
    class(local_outlier_factor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp)::scores(x%n_rows)
    scores=self%score_samples_mutable(x)-self%offset_
  end function
  function lof_predict_mutable(self,x)result(labels)
    class(local_outlier_factor),intent(inout)::self
    real(dp),optional,intent(in)::x(:,:)
    integer,allocatable::labels(:)
    call check_query(self)
    if(present(x))then
      labels=outlier_labels(self%decision_function_mutable(x),0._dp)
    else
      labels=outlier_labels(self%negative_outlier_factor_,self%offset_)
    end if
  end function
  function lof_predict_sparse_mutable(self,x)result(labels)
    class(local_outlier_factor),intent(inout)::self
    type(csr_matrix),intent(in)::x
    integer::labels(x%n_rows)
    labels=outlier_labels(self%decision_function_mutable(x),0._dp)
  end function
end module
