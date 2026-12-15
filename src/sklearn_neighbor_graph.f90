! Native graph transformers following sklearn.neighbors._graph / _base.
! See THIRD_PARTY_NOTICES.md for the scikit-learn BSD attribution.
module sklearn_neighbor_graph
  use sklearn_common, only: dp, require, check_x, argsort
  use sklearn_neighbor_query,only:neighbor_query_state,check_neighbor_x
  use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
  use sklearn_distance_metrics,only:distance_metric
  use sklearn_neighbor_selection,only:pairwise_knn_order
  use sklearn_neighbor_sparse_query,only:sparse_neighbor_controls,sparse_kneighbors,sparse_radius_graph
  use sklearn_sparse
  use sklearn_transformer_protocol,only:dense_transformer
  use sklearn_feature_storage,only:composition_matrix,composition_validate
  use sklearn_feature_extraction,only:feature_string
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite, ieee_is_nan
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  private
  public :: kneighbors_transformer, radius_neighbors_transformer
  type, abstract, extends(dense_transformer) :: graph_transformer
    character(16) :: mode='distance', metric='minkowski'
    real(dp) :: p=2
    character(16)::algorithm='auto',fit_method_='brute'
    integer::leaf_size=30
    type(neighbor_metric_parameters)::metric_params
    type(distance_metric),allocatable::metric_object
    type(neighbor_query_state),private::query_
    type(distance_metric),allocatable,private::sparse_metric_state_
    type(neighbor_metric_parameters),private::params_
    logical,private::object_metric_=.false.
    type(feature_string),allocatable::feature_names_in_(:)
    integer :: n_features_in_=0,n_features_out_=0,n_samples_fit_=0
    real(dp), allocatable, private :: x_(:,:)
    type(csr_matrix), private :: graph_
    logical, private :: sparse_precomputed_=.false.,sparse_features_=.false.
    character(16), private :: metric_='minkowski'
    real(dp), private :: p_=2
  contains
    procedure::fit_data=>graph_fit_data
    procedure::map_data=>graph_map_data
    procedure::feature_names=>graph_protocol_names
    procedure::fit_map_data=>graph_fit_map_data
    procedure::fit_storage=>graph_fit_storage
    procedure::fit_map_storage=>graph_fit_map_storage
    procedure::map_storage=>graph_map_storage
    procedure::map_storage_mutable=>graph_map_storage_mutable
    procedure::bridge_reset=>graph_reset
    procedure::is_fitted=>graph_is_fitted
    procedure::bridge_features=>graph_features
    procedure::bridge_pairwise=>graph_pairwise
    procedure::bridge_allows_nan=>graph_allows_nan
    procedure :: fit_dense
    procedure :: fit_sparse
    generic :: fit=>fit_dense,fit_sparse
    procedure :: transform_dense
    procedure :: transform_sparse
    generic :: transform=>transform_dense,transform_sparse
    procedure :: fit_transform_dense
    procedure :: fit_transform_sparse
    generic :: fit_transform=>fit_transform_dense,fit_transform_sparse
    procedure :: get_feature_names_out=>feature_names
  end type
  type, extends(graph_transformer) :: kneighbors_transformer
    integer :: n_neighbors=5
  end type
  type, extends(graph_transformer) :: radius_neighbors_transformer
    real(dp) :: radius=1
  end type
contains
  subroutine parameters(self,fitting)
    class(graph_transformer),intent(in)::self
    logical,optional,intent(in)::fitting
    logical::fit
    fit=.true.;if(present(fitting))fit=fitting
    call require(self%mode=='distance'.or.self%mode=='connectivity','invalid neighbor graph mode')
    if(fit)then
      call require(.not.ieee_is_nan(self%p),'neighbor p is NaN')
      call require(self%p>0,'neighbor p must be positive')
      call require(self%leaf_size>0,'neighbor leaf_size must be positive')
      call require(any(self%algorithm==[character(16)::'auto','brute','kd_tree','ball_tree']), &
        'unknown neighbor algorithm')
    end if
    select type(self)
    type is(kneighbors_transformer)
      call require(self%n_neighbors>0.and.self%n_neighbors<huge(1)-1,'invalid graph n_neighbors')
    type is(radius_neighbors_transformer)
      call require(.not.ieee_is_nan(self%radius),'radius is NaN')
      call require(self%radius>=0,'radius must be nonnegative')
    end select
  end subroutine
  logical function is_radius(self)result(value)
    class(graph_transformer),intent(in)::self
    value=.false.
    select type(self)
    type is(radius_neighbors_transformer)
      value=.true.
    end select
  end function
  integer function fit_neighbors(self)result(k)
    class(graph_transformer),intent(in)::self
    k=5
    select type(self)
    type is(kneighbors_transformer)
      k=self%n_neighbors
    end select
  end function
  subroutine fit_dense(self,x,feature_names)
    class(graph_transformer), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    call parameters(self)
    if(allocated(self%sparse_metric_state_))deallocate(self%sparse_metric_state_)
    if(allocated(self%metric_object))then
      call check_x(x)
    else
      call check_neighbor_x(x,self%metric)
    end if
    if(self%metric=='precomputed'.and..not.allocated(self%metric_object)) then
      call require(size(x,1)==size(x,2),'precomputed fit matrix must be square')
      call require(all(x>=0),'precomputed distances must be nonnegative')
    end if
    call self%query_%fit(x,self%metric,self%p,self%algorithm,self%leaf_size,fit_neighbors(self), &
      metric_object=self%metric_object,metric_params=self%metric_params,radius_only=is_radius(self))
    self%object_metric_=allocated(self%metric_object)
    self%fit_method_=self%query_%fit_method()
    self%x_=x; self%sparse_precomputed_=.false.;self%sparse_features_=.false.
    self%graph_=csr_matrix()
    self%metric_=self%metric; self%p_=self%p
    if(self%object_metric_)then
      self%metric_='__object__';self%params_=neighbor_metric_parameters()
    else
      call self%metric_params%resolve(self%metric,self%p,self%metric_,self%p_,self%params_)
    end if
    self%n_features_in_=size(x,2); self%n_samples_fit_=size(x,1); self%n_features_out_=size(x,1)
    call record_names(self,feature_names)
  end subroutine
  subroutine fit_sparse(self,x,feature_names)
    class(graph_transformer), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    type(feature_string),optional,intent(in)::feature_names(:)
    character(16)::effective,resolved
    real(dp)::power
    type(neighbor_query_state)::empty
    integer::count
    real(dp)::r
    call parameters(self); call x%validate()
    if(allocated(self%sparse_metric_state_))deallocate(self%sparse_metric_state_)
    self%object_metric_=allocated(self%metric_object);self%fit_method_='brute'
    if(self%metric/='precomputed'.or.self%object_metric_)then
      count=1;r=0
      select type(self)
      type is(kneighbors_transformer)
        count=self%n_neighbors
      type is(radius_neighbors_transformer)
        r=self%radius
      end select
      if(self%object_metric_)then
        call self%query_%fit_csr(x,self%metric_object)
        allocate(self%sparse_metric_state_,source=self%metric_object%parameter_copy())
        effective='__object__';power=self%p;self%params_=neighbor_metric_parameters()
      else
        call self%metric_params%resolve(self%metric,self%p,resolved,power,self%params_)
        if(self%metric=='minkowski')call require(.not.allocated(self%metric_params%w), &
          'unsupported sparse weighted Minkowski metric')
        call sparse_neighbor_controls(x,resolved,power,self%algorithm,self%leaf_size,count,r,effective)
        self%query_=empty
      end if
      self%graph_=x;self%sparse_features_=.true.;self%sparse_precomputed_=.false.
      if(allocated(self%x_))deallocate(self%x_)
      self%metric_=effective;self%p_=power
      self%n_features_in_=x%n_cols;self%n_samples_fit_=x%n_rows;self%n_features_out_=x%n_rows
      call record_names(self,feature_names)
      return
    end if
    call require(x%n_rows>0.and.x%n_cols==x%n_rows,'precomputed CSR fit matrix must be nonempty and square')
    call require(all(ieee_is_finite(x%data)),'precomputed CSR contains nonfinite distances')
    call require(all(x%data>=0),'precomputed CSR distances must be nonnegative')
    call sparse_neighbor_controls(x,'precomputed',self%p,self%algorithm,self%leaf_size, &
      fit_neighbors(self),0._dp,effective)
    ! Source sparse refits clear the previous fitted tree and metric state.
    self%query_=empty;self%params_=neighbor_metric_parameters()
    self%graph_=x; self%sparse_precomputed_=.true.;self%sparse_features_=.false.
    if(allocated(self%x_)) deallocate(self%x_)
    self%metric_=self%metric; self%p_=self%p
    self%n_features_in_=x%n_cols; self%n_samples_fit_=x%n_rows; self%n_features_out_=x%n_rows
    call record_names(self,feature_names)
  end subroutine
  function transform_dense(self,x,self_query) result(graph)
    class(graph_transformer),intent(in)::self
    real(dp),intent(in),optional::x(:,:)
    logical,intent(in),optional::self_query
    type(csr_matrix)::graph,query
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    logical::same
    integer::k
    call require(self%n_samples_fit_>0,'neighbor transformer is not fitted')
    call parameters(self,.false.)
    same=.false.;if(present(self_query))same=self_query
    if(present(x))then
      if(allocated(self%metric_object))then
        call check_x(x)
      else
        call check_neighbor_x(x,self%metric)
      end if
      call require(size(x,2)==self%n_features_in_,'neighbor query feature count mismatch')
      if(same)then
        call require(.not.self%sparse_features_,'self_query after CSR fitting requires a CSR query')
        call require(allocated(self%x_),'self_query requires dense fitting storage')
        call require(all(shape(x)==shape(self%x_)),'self_query requires training shape')
        call require(all(ieee_is_nan(x).eqv.ieee_is_nan(self%x_)),'self_query requires training values')
        call require(all(pack(x,.not.ieee_is_nan(x))==pack(self%x_,.not.ieee_is_nan(self%x_))), &
          'self_query requires training values')
      end if
    end if
    if(self%metric_=='precomputed')then
      if(.not.present(x).and.self%sparse_precomputed_)call live_sparse_precomputed(self)
      if(present(x))then
        call require(all(x>=0),'precomputed query distances must be nonnegative')
        query=csr_from_dense(x,.true.)
      else if(self%sparse_precomputed_)then
        query=self%graph_
      else
        query=csr_from_dense(self%x_,.true.)
      end if
      graph=select_graph(self,query,.not.present(x),.false.);return
    end if
    select type(self)
    type is(kneighbors_transformer)
      k=self%n_neighbors;if(self%mode=='distance')k=k+1
      if(self%sparse_features_)then
        if(self%object_metric_)then
          call self%query_%kneighbors_from_csr(self%graph_,x,distances,indices,k)
        else
          call sparse_parameters(self)
          call sparse_kneighbors(self%graph_,x,distances,indices,k,effective_metric(self),self%p_)
        end if
      else if(same.and.present(x))then
        call self%query_%kneighbors(self%x_,distances=distances,indices=indices, &
          n_neighbors=k,exclude_self=.false.,allow_nan=.true.)
      else
        call self%query_%kneighbors(self%x_,x,distances,indices,k,allow_nan=.true.)
      end if
      graph=knn_graph(distances,indices,self%n_samples_fit_,self%mode)
    type is(radius_neighbors_transformer)
      if(self%sparse_features_)then
        call require(.not.self%object_metric_,'brute radius queries require a named metric')
        call sparse_parameters(self)
        graph=sparse_radius_graph(self%graph_,x,self%radius,effective_metric(self),self%mode=='distance',self%p_)
      else if(same.and.present(x))then
        graph=self%query_%radius_graph(self%x_,radius=self%radius,exclude_self=.false., &
          sort_results=self%mode=='distance',allow_nan=.true.)
      else
        graph=self%query_%radius_graph(self%x_,x,self%radius,sort_results=self%mode=='distance',allow_nan=.true.)
      end if
      if(self%mode=='connectivity')graph%data=1
    end select
  end function
  subroutine live_sparse_precomputed(self)
    class(graph_transformer),intent(in)::self
    ! Source's sparse precomputed fast path consults the live metric. If it
    ! changed, its generic pairwise reducer rejects CSR arrays instead.
    call require(self%metric=='precomputed'.and..not.allocated(self%metric_object), &
      'sparse precomputed graph queries require a live precomputed metric')
  end subroutine
  subroutine sparse_parameters(self)
    class(graph_transformer),intent(in)::self
    if(self%metric_=='euclidean')return
    call require(.not.self%params_%configured(),'unsupported sparse named metric parameters')
  end subroutine
  function transform_sparse(self,x,self_query) result(graph)
    class(graph_transformer), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    logical,optional,intent(in)::self_query
    type(csr_matrix) :: graph
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    integer::k
    logical::same
    call require(self%n_samples_fit_>0,'neighbor transformer is not fitted');call parameters(self,.false.)
    if(self%metric_=='precomputed')then
      call live_sparse_precomputed(self)
      graph=select_graph(self,x,.false.,.true.);return
    end if
    if(.not.self%sparse_features_)call require(self%fit_method_=='brute','tree neighbor queries require dense input')
    same=.false.;if(present(self_query))same=self_query
    if(self%object_metric_)then
      select type(self)
      type is(kneighbors_transformer)
        k=self%n_neighbors;if(self%mode=='distance')k=k+1
        if(self%sparse_features_)then
          call self%query_%kneighbors_from_csr(self%graph_,distances=distances,indices=indices, &
            n_neighbors=k,x_csr=x,metric_state=self%sparse_metric_state_)
        else
          call self%query_%kneighbors_csr(self%x_,x,distances,indices,k)
        end if
        graph=knn_graph(distances,indices,self%n_samples_fit_,self%mode)
      type is(radius_neighbors_transformer)
        call require(.not.self%sparse_features_,'brute radius queries require a named metric')
        graph=self%query_%radius_graph_csr(self%x_,x,self%radius,sort_results=self%mode=='distance')
        if(self%mode=='connectivity')graph%data=1
      end select
      return
    end if
    if(.not.self%sparse_features_.and.self%query_%uses_metric_parameters())then
      select type(self)
      type is(kneighbors_transformer)
        k=self%n_neighbors;if(self%mode=='distance')k=k+1
        call self%query_%kneighbors_csr(self%x_,x,distances,indices,k)
        graph=knn_graph(distances,indices,self%n_samples_fit_,self%mode)
      type is(radius_neighbors_transformer)
        graph=self%query_%radius_graph_csr(self%x_,x,self%radius,sort_results=self%mode=='distance')
        if(self%mode=='connectivity')graph%data=1
      end select
      return
    end if
    if(self%sparse_features_)call sparse_parameters(self)
    if(same)then
      call require(self%sparse_features_,'self_query requires CSR fitting storage')
      call x%validate()
      call require(x%n_rows==self%n_samples_fit_.and.x%n_cols==self%n_features_in_,'self_query requires training shape')
      call require(size(x%data)==size(self%graph_%data),'self_query requires training CSR storage')
      call require(all(x%indptr==self%graph_%indptr).and.all(x%indices==self%graph_%indices).and. &
        all(x%data==self%graph_%data),'self_query requires training CSR storage')
      graph=training_graph(self,.true.);return
    end if
    select type(self)
    type is(kneighbors_transformer)
      k=self%n_neighbors;if(self%mode=='distance')k=k+1
      if(self%sparse_features_)then
        call sparse_kneighbors(self%graph_,x,distances,indices,k,effective_metric(self),self%p_)
      else
        call sparse_kneighbors(self%x_,x,distances,indices,k,effective_metric(self),self%p_)
      end if
      graph=knn_graph(distances,indices,self%n_samples_fit_,self%mode)
    type is(radius_neighbors_transformer)
      if(self%sparse_features_)then
        graph=sparse_radius_graph(self%graph_,x,self%radius,effective_metric(self),self%mode=='distance',self%p_)
      else
        graph=sparse_radius_graph(self%x_,x,self%radius,effective_metric(self),self%mode=='distance',self%p_)
      end if
      if(self%mode=='connectivity')graph%data=1
    end select
  end function
  function effective_metric(self)result(metric)
    class(graph_transformer),intent(in)::self
    character(16)::metric
    metric=self%metric_
    if(metric=='minkowski')then
      if(self%p_==1)metric='manhattan'
      if(self%p_==2)metric='euclidean'
      if(.not.ieee_is_finite(self%p_))metric='chebyshev'
    end if
  end function
  function training_graph(self,include_self)result(graph)
    class(graph_transformer),intent(in)::self
    logical,intent(in)::include_self
    type(csr_matrix)::graph,owned
    real(dp),allocatable::distances(:,:)
    integer,allocatable::indices(:,:)
    integer::k
    ! sklearn copies CSR fitting input. Explicit training transforms therefore
    ! use equal-valued operands with distinct identity, including fit_transform.
    if(include_self)owned=self%graph_
    select type(self)
    type is(kneighbors_transformer)
      k=self%n_neighbors;if(self%mode=='distance')k=k+1
      if(include_self)then
        call sparse_kneighbors(owned,self%graph_,distances,indices,k,effective_metric(self),self%p_)
      else
        call sparse_kneighbors(self%graph_,distances=distances,indices=indices,k=k, &
          metric=effective_metric(self),power=self%p_)
      end if
      graph=knn_graph(distances,indices,self%n_samples_fit_,self%mode)
    type is(radius_neighbors_transformer)
      if(include_self)then
        graph=sparse_radius_graph(owned,self%graph_,self%radius,effective_metric(self),self%mode=='distance',self%p_)
      else
        graph=sparse_radius_graph(self%graph_,radius=self%radius,metric=effective_metric(self), &
          sort_results=self%mode=='distance',power=self%p_)
      end if
      if(self%mode=='connectivity')graph%data=1
    end select
  end function
  function knn_graph(distances,indices,n,mode)result(graph)
    real(dp),intent(in)::distances(:,:)
    integer,intent(in)::indices(:,:),n
    character(*),intent(in)::mode
    type(csr_matrix)::graph
    integer::m,k,i
    call require(all(indices>=1).and.all(indices<=n),'neighbor graph contains missing neighbor indices')
    m=size(indices,1);k=size(indices,2)
    call require(int(m,int64)*k<huge(1),'neighbor graph exceeds integer capacity')
    graph%n_rows=m;graph%n_cols=n
    graph%indptr=[(1+i*k,i=0,m)]
    graph%indices=reshape(transpose(indices),[m*k])
    graph%data=reshape(transpose(distances),[m*k])
    if(mode=='connectivity')graph%data=1
  end function
  function select_graph(self,query,exclude_self,sparse_order) result(graph)
    class(graph_transformer), intent(in) :: self
    type(csr_matrix), intent(in) :: query
    logical, intent(in) :: exclude_self,sparse_order
    type(csr_matrix) :: graph
    integer, allocatable :: order(:),cols(:)
    real(dp), allocatable :: vals(:)
    integer :: i,j,k,n,take,used,removed,capacity,slot
    integer(int64) :: capacity64
    call query%validate()
    call require(query%n_rows>0.and.query%n_cols==self%n_samples_fit_,'invalid neighbor graph query shape')
    call require(all(ieee_is_finite(query%data)),'neighbor distances exceed finite working range')
    call require(all(query%data>=0),'neighbor distances must be nonnegative')
    capacity64=size(query%data,kind=int64)
    select type(self)
    type is(kneighbors_transformer)
      take=self%n_neighbors; if(self%mode=='distance') take=take+1
      capacity64=int(query%n_rows,int64)*take
    end select
    call require(capacity64<huge(1),'neighbor graph exceeds integer capacity'); capacity=int(capacity64)
    graph%n_rows=query%n_rows; graph%n_cols=query%n_cols
    allocate(graph%indptr(query%n_rows+1),cols(capacity),vals(capacity)); used=0; graph%indptr(1)=1
    do i=1,query%n_rows
      n=query%indptr(i+1)-query%indptr(i)
      order=argsort(query%data(query%indptr(i):query%indptr(i+1)-1))
      select type(self)
      type is(kneighbors_transformer)
        take=self%n_neighbors; if(self%mode=='distance') take=take+1
        k=take; if(exclude_self) k=k+1
        call require(k<=self%n_samples_fit_,'not enough stored neighbors or fitted samples for requested graph')
        call require(n>=k,'not enough stored neighbors for requested graph')
        if(.not.sparse_order.and..not.(exclude_self.and.self%sparse_precomputed_)) &
          order=pairwise_knn_order(query%data(query%indptr(i):query%indptr(i+1)-1),k)
        ! sklearn removes self, or the first selected entry if self was not selected.
        removed=0
        if(exclude_self) then
          do j=1,k
            slot=query%indptr(i)+order(j)-1
            if(query%indices(slot)==i) then
              call require(removed==0,'duplicate self entries are unsupported in implicit training query')
              removed=j
            end if
          end do
          if(removed==0) removed=1
        end if
        do j=1,k
          if(j==removed) cycle
          slot=query%indptr(i)+order(j)-1
          used=used+1; cols(used)=query%indices(slot); vals(used)=query%data(slot)
        end do
      type is(radius_neighbors_transformer)
        do j=1,n
          slot=query%indptr(i)+j-1
          if(self%mode=='distance'.or.sparse_order.or.(exclude_self.and.self%sparse_precomputed_)) &
            slot=query%indptr(i)+order(j)-1
          if(exclude_self.and.query%indices(slot)==i) cycle
          if(query%data(slot)>self%radius) cycle
          used=used+1; cols(used)=query%indices(slot); vals(used)=query%data(slot)
        end do
      end select
      graph%indptr(i+1)=used+1
    end do
    graph%indices=cols(:used); graph%data=vals(:used)
    if(self%mode=='connectivity') graph%data=1
  end function
  function fit_transform_dense(self,x,feature_names) result(graph)
    class(graph_transformer), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix) :: graph
    call self%fit(x,feature_names); graph=self%transform(x,self_query=.true.)
  end function
  function fit_transform_sparse(self,x,feature_names) result(graph)
    class(graph_transformer), intent(inout) :: self
    type(csr_matrix), intent(in) :: x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(csr_matrix) :: graph
    call self%fit(x,feature_names);graph=self%transform(x,self_query=.true.)
  end function
  function feature_names(self,input_features) result(names)
    class(graph_transformer), intent(in) :: self
    type(feature_string),optional,intent(in)::input_features(:)
    character(48), allocatable :: names(:)
    character(32) :: prefix
    integer :: i
    call require(self%n_samples_fit_>0,'neighbor transformer is not fitted')
    call check_names(self,input_features)
    select type(self)
    type is(kneighbors_transformer)
      prefix='kneighborstransformer'
    type is(radius_neighbors_transformer)
      prefix='radiusneighborstransformer'
    end select
    allocate(names(self%n_features_out_))
    do i=1,size(names)
      write(names(i),'(a,i0)') trim(prefix),i-1
    end do
  end function

  subroutine record_names(self,names)
    class(graph_transformer),intent(inout)::self
    type(feature_string),optional,intent(in)::names(:)
    integer::i
    if(allocated(self%feature_names_in_))deallocate(self%feature_names_in_)
    if(present(names))then
      call require(size(names)==self%n_features_in_,'neighbor graph input name count mismatch')
      do i=1,size(names)
        call require(allocated(names(i)%text),'neighbor graph input name is unallocated')
      end do
      self%feature_names_in_=names
    end if
  end subroutine
  subroutine check_names(self,names)
    class(graph_transformer),intent(in)::self
    type(feature_string),optional,intent(in)::names(:)
    integer::i
    if(.not.present(names))return
    call require(size(names)==self%n_features_in_,'neighbor graph input name count mismatch')
    do i=1,size(names)
      call require(allocated(names(i)%text),'neighbor graph input name is unallocated')
      if(allocated(self%feature_names_in_))call require(names(i)%text==self%feature_names_in_(i)%text, &
        'neighbor graph input feature names differ')
    end do
  end subroutine
  subroutine graph_fit_data(self,x,feature_names)
    class(graph_transformer),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    call self%fit(x,feature_names)
  end subroutine
  function graph_map_data(self,x)result(z)
    class(graph_transformer),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    type(csr_matrix)::g
    g=self%transform(x);z=g%to_dense()
  end function
  recursive function graph_fit_map_data(self,x,feature_names)result(z)
    class(graph_transformer),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    type(feature_string),optional,intent(in)::feature_names(:)
    real(dp),allocatable::z(:,:)
    type(csr_matrix)::g
    g=self%fit_transform(x,feature_names);z=g%to_dense()
  end function
  function graph_protocol_names(self,input_features)result(names)
    class(graph_transformer),intent(in)::self
    type(feature_string),optional,intent(in)::input_features(:)
    type(feature_string),allocatable::names(:)
    character(48),allocatable::raw(:)
    integer::i
    raw=self%get_feature_names_out(input_features);allocate(names(size(raw)))
    do i=1,size(raw);names(i)%text=trim(raw(i));end do
  end function
  recursive subroutine graph_fit_storage(self,x,feature_names)
    class(graph_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    call composition_validate(x)
    if(allocated(x%dense))then
      call self%fit(x%dense,feature_names)
    else
      call self%fit(x%sparse,feature_names)
    end if
  end subroutine
  recursive function graph_fit_map_storage(self,x,feature_names)result(z)
    class(graph_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(feature_string),optional,intent(in)::feature_names(:)
    type(composition_matrix)::z
    call self%fit_storage(x,feature_names)
    if(allocated(x%dense))then
      z%sparse=self%transform(x%dense,self_query=.true.)
    else
      z%sparse=self%transform(x%sparse,self_query=.true.)
    end if
  end function
  recursive function graph_map_storage(self,x)result(z)
    class(graph_transformer),intent(in)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    class(graph_transformer),allocatable::working
    call composition_validate(x)
    if(allocated(x%dense))then
      z%sparse=self%transform(x%dense)
    else
      ! Read-only composition owns its working copy; mutable routes below
      ! preserve Source CSR canonicalization in the fitted estimator.
      allocate(working,source=self);z%sparse=working%transform(x%sparse)
    end if
  end function
  recursive function graph_map_storage_mutable(self,x)result(z)
    class(graph_transformer),intent(inout)::self
    type(composition_matrix),intent(in)::x
    type(composition_matrix)::z
    call composition_validate(x)
    if(allocated(x%dense))then
      z%sparse=self%transform(x%dense)
    else
      z%sparse=self%transform(x%sparse)
    end if
  end function
  subroutine graph_reset(self)
    class(graph_transformer),intent(inout)::self
    type(neighbor_query_state)::empty
    if(allocated(self%x_))deallocate(self%x_)
    if(allocated(self%sparse_metric_state_))deallocate(self%sparse_metric_state_)
    if(allocated(self%feature_names_in_))deallocate(self%feature_names_in_)
    self%query_=empty;self%params_=neighbor_metric_parameters();self%graph_=csr_matrix()
    self%object_metric_=.false.;self%sparse_precomputed_=.false.;self%sparse_features_=.false.
    self%metric_='minkowski';self%p_=2;self%fit_method_='brute'
    self%n_features_in_=0;self%n_features_out_=0;self%n_samples_fit_=0
  end subroutine
  logical function graph_is_fitted(self)result(ok)
    class(graph_transformer),intent(in)::self
    ok=self%n_samples_fit_>0
  end function
  integer function graph_features(self)result(n)
    class(graph_transformer),intent(in)::self
    n=self%n_features_in_
  end function
  logical function graph_pairwise(self)result(ok)
    class(graph_transformer),intent(in)::self
    ok=self%metric=='precomputed'.and..not.allocated(self%metric_object)
  end function
  logical function graph_allows_nan(self)result(ok)
    class(graph_transformer),intent(in)::self
    ok=self%metric=='nan_euclidean'.and..not.allocated(self%metric_object)
  end function
end module
