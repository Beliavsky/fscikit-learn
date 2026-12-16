! sklearn 1.6.1 model_selection/_search.py and utils/_random.pyx (BSD-3-Clause).
! Typed parameter storage/adapters are original MIT contributions.
module sklearn_parameter_space
  use sklearn_clusterer_box,only:clusterer_box
  use sklearn_sparse,only:csr_matrix
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_gp_kernels,only:gp_kernel
  use sklearn_distance_metrics,only:distance_metric
  use sklearn_neighbor_metric_params,only:neighbor_metric_parameters
  use sklearn_common, only: dp,require
  use sklearn_legacy_rng, only: legacy_random_state
  implicit none
  private
  public :: parameter_value,parameter_item,parameter_set,parameter_axis,parameter_grid
  public :: param,affinity_param,enumerate_grids,sample_parameters
  abstract interface
    function affinity_graph_callback(x)result(graph)
      import composition_matrix
      type(composition_matrix),intent(in)::x
      type(composition_matrix)::graph
    end function
    function matrix_metric_callback(x)result(values)
      import dp
      real(dp),intent(in)::x(:,:)
      real(dp),allocatable::values(:,:)
    end function
    function pooling_callback(x)result(values)
      import dp
      real(dp),intent(in)::x(:,:)
      real(dp),allocatable::values(:)
    end function
    function graph_callback(x)result(graph)
      import dp,composition_matrix
      real(dp),intent(in)::x(:,:)
      type(composition_matrix)::graph
    end function
    function point_metric_callback(x,y)result(value)
      import dp
      real(dp),intent(in)::x(:),y(:)
      real(dp)::value
    end function
  end interface
  type :: parameter_value
    integer :: kind=0,integer=0
    real(dp) :: real=0
    logical :: logical=.false.
    character(:), allocatable :: text
    real(dp), allocatable :: vector(:)
    real(dp),allocatable::matrix(:,:)
    type(clusterer_box),allocatable::clusterer
    type(gp_kernel),allocatable::kernel
    type(csr_matrix),allocatable::sparse
    type(distance_metric),allocatable::distance
    type(neighbor_metric_parameters),allocatable::neighbor_parameters
    procedure(affinity_graph_callback),pointer,nopass::affinity_function=>null()
    procedure(point_metric_callback),pointer,nopass::callback=>null()
    procedure(graph_callback),pointer,nopass::connectivity_callback=>null()
    procedure(pooling_callback),pointer,nopass::pooling_function=>null()
    procedure(matrix_metric_callback),pointer,nopass::matrix_metric_function=>null()
  contains
    procedure :: as_real,as_integer,as_logical,as_text,as_real_vector
    procedure :: as_gp_kernel
    procedure :: as_distance_metric,as_neighbor_metric_parameters
    procedure :: as_real_matrix
  end type
  abstract interface
    function parameter_distribution(rng) result(value)
      import legacy_random_state,parameter_value
      type(legacy_random_state), intent(inout) :: rng
      type(parameter_value) :: value
    end function
  end interface
  type :: parameter_item
    character(:), allocatable :: name
    type(parameter_value) :: value
  end type
  type :: parameter_set
    type(parameter_item), allocatable :: items(:)
  contains
    procedure :: find=>find_parameter
    procedure :: get=>get_parameter
  end type
  type :: parameter_axis
    character(:), allocatable :: name
    type(parameter_value), allocatable :: values(:)
    procedure(parameter_distribution), pointer, nopass :: rvs=>null()
  end type
  type :: parameter_grid
    type(parameter_axis), allocatable :: axes(:)
  contains
    procedure :: enumerate=>enumerate_grid
    procedure :: length=>grid_length
    procedure :: at=>grid_item
  end type
  interface param
    module procedure real_param,integer_param,logical_param,text_param,none_param,real_vector_param,integer_vector_param,gp_kernel_param,real_matrix_param,integer_matrix_param,distance_metric_param,neighbor_parameters_param,metric_callback_param,connectivity_callback_param,sparse_matrix_param,pooling_callback_param,matrix_metric_param,clusterer_param
  end interface
contains
  function affinity_param(func)result(value)
    procedure(affinity_graph_callback)::func
    type(parameter_value)::value
    value%kind=17;value%affinity_function=>func
  end function
  function clusterer_param(model)result(value)
    type(clusterer_box),intent(in)::model
    type(parameter_value)::value
    value%kind=16;value%clusterer=model%constructor_copy()
  end function
  function matrix_metric_param(func)result(value)
    procedure(matrix_metric_callback)::func
    type(parameter_value)::value
    value%kind=15;value%matrix_metric_function=>func
  end function
  function pooling_callback_param(func)result(value)
    procedure(pooling_callback)::func
    type(parameter_value)::value
    value%kind=14;value%pooling_function=>func
  end function
  function sparse_matrix_param(matrix)result(value)
    type(csr_matrix),intent(in)::matrix
    type(parameter_value)::value
    call matrix%validate();value%kind=13;value%sparse=matrix
  end function
  function connectivity_callback_param(func)result(value)
    procedure(graph_callback)::func
    type(parameter_value)::value
    value%kind=12;value%connectivity_callback=>func
  end function
  function metric_callback_param(func)result(value)
    procedure(point_metric_callback)::func
    type(parameter_value)::value
    value%kind=11;value%callback=>func
  end function
  function distance_metric_param(metric)result(value)
    type(distance_metric),intent(in)::metric
    type(parameter_value)::value
    call require(metric%type_name()/='Uninitialized','parameter DistanceMetric must be initialized')
    value%kind=9;value%distance=metric%parameter_copy()
  end function
  function neighbor_parameters_param(parameters)result(value)
    type(neighbor_metric_parameters),intent(in)::parameters
    type(parameter_value)::value
    value%kind=10;value%neighbor_parameters=parameters
  end function
  function as_distance_metric(self)result(metric)
    class(parameter_value),intent(in)::self
    type(distance_metric)::metric
    call require(self%kind==9,'parameter value must be a DistanceMetric')
    call require(allocated(self%distance),'parameter DistanceMetric is unallocated')
    metric=self%distance%parameter_copy()
  end function
  function as_neighbor_metric_parameters(self)result(parameters)
    class(parameter_value),intent(in)::self
    type(neighbor_metric_parameters)::parameters
    call require(self%kind==10,'parameter value must be neighbor metric parameters')
    call require(allocated(self%neighbor_parameters),'parameter neighbor metric parameters are unallocated')
    parameters=self%neighbor_parameters
  end function
  function real_matrix_param(numbers)result(value)
    real(dp),intent(in)::numbers(:,:)
    type(parameter_value)::value
    value%kind=8;value%matrix=numbers
  end function
  function integer_matrix_param(numbers)result(value)
    integer,intent(in)::numbers(:,:)
    type(parameter_value)::value
    value%kind=8;value%matrix=real(numbers,dp)
  end function
  function as_real_matrix(self)result(numbers)
    class(parameter_value),intent(in)::self
    real(dp),allocatable::numbers(:,:)
    call require(self%kind==8,'parameter value must be a numeric matrix')
    call require(allocated(self%matrix),'parameter matrix is unallocated');numbers=self%matrix
  end function
  function gp_kernel_param(kernel)result(value)
    type(gp_kernel),intent(in)::kernel
    type(parameter_value)::value
    call require(kernel%is_set(),'GP kernel parameter must be configured; use param() for None')
    value%kind=7;value%kernel=kernel
  end function
  function as_gp_kernel(self)result(kernel)
    class(parameter_value),intent(in)::self
    type(gp_kernel)::kernel
    call require(self%kind==7,'parameter value must be a GP kernel')
    call require(allocated(self%kernel),'parameter GP kernel is unallocated')
    kernel=self%kernel
  end function
  function real_vector_param(numbers) result(value)
    real(dp), intent(in) :: numbers(:)
    type(parameter_value) :: value
    value%kind=6;value%vector=numbers
  end function
  function integer_vector_param(numbers) result(value)
    integer, intent(in) :: numbers(:)
    type(parameter_value) :: value
    value%kind=6;value%vector=real(numbers,dp)
  end function
  function as_real_vector(self) result(value)
    class(parameter_value), intent(in) :: self
    real(dp), allocatable :: value(:)
    call require(self%kind==6,'parameter value must be a numeric vector')
    call require(allocated(self%vector),'parameter vector is unallocated')
    value=self%vector
  end function
  function none_param() result(value)
    type(parameter_value) :: value
    value%kind=5
  end function
  function real_param(number) result(value)
    real(dp), intent(in) :: number
    type(parameter_value) :: value
    value%kind=1;value%real=number
  end function
  function integer_param(number) result(value)
    integer, intent(in) :: number
    type(parameter_value) :: value
    value%kind=2;value%integer=number
  end function
  function logical_param(flag) result(value)
    logical, intent(in) :: flag
    type(parameter_value) :: value
    value%kind=3;value%logical=flag
  end function
  function text_param(text) result(value)
    character(*), intent(in) :: text
    type(parameter_value) :: value
    value%kind=4;value%text=text
  end function
  real(dp) function as_real(self) result(value)
    class(parameter_value), intent(in) :: self
    call require(self%kind==1.or.self%kind==2,'parameter value must be numeric')
    value=self%real;if(self%kind==2) value=real(self%integer,dp)
  end function
  integer function as_integer(self) result(value)
    class(parameter_value), intent(in) :: self
    call require(self%kind==2,'parameter value must be integer')
    value=self%integer
  end function
  logical function as_logical(self) result(value)
    class(parameter_value), intent(in) :: self
    call require(self%kind==3,'parameter value must be logical')
    value=self%logical
  end function
  function as_text(self) result(value)
    class(parameter_value), intent(in) :: self
    character(:), allocatable :: value
    call require(self%kind==4,'parameter value must be text')
    call require(allocated(self%text),'parameter text is unallocated');value=self%text
  end function
  integer function find_parameter(self,name) result(index)
    class(parameter_set), intent(in) :: self
    character(*), intent(in) :: name
    integer :: i
    index=0;if(.not.allocated(self%items)) return
    do i=1,size(self%items)
      if(.not.allocated(self%items(i)%name)) cycle
      if(len(name)/=len(self%items(i)%name)) cycle
      if(name==self%items(i)%name) then
        index=i;return
      end if
    end do
  end function
  function get_parameter(self,name) result(value)
    class(parameter_set), intent(in) :: self
    character(*), intent(in) :: name
    type(parameter_value) :: value
    integer :: i
    i=self%find(name);call require(i>0,'parameter name was not found');value=self%items(i)%value
  end function
  function sorted_axes(grid,allow_distributions) result(order)
    class(parameter_grid), intent(in) :: grid
    logical, intent(in) :: allow_distributions
    integer, allocatable :: order(:)
    integer :: n,i,j,key
    n=0;if(allocated(grid%axes)) n=size(grid%axes)
    order=[(i,i=1,n)]
    do i=1,n
      call require(allocated(grid%axes(i)%name),'parameter axis name is unallocated')
      call require(.not.(associated(grid%axes(i)%rvs).and.allocated(grid%axes(i)%values)), &
        'parameter axis must choose values or a distribution')
      if(associated(grid%axes(i)%rvs)) then
        call require(allow_distributions,'ParameterGrid does not accept distributions')
      else
        call require(allocated(grid%axes(i)%values),'parameter axis values are unallocated')
        call require(size(grid%axes(i)%values)>0,'parameter axis values must be nonempty')
        do j=1,size(grid%axes(i)%values)
          call validate_value(grid%axes(i)%values(j))
        end do
      end if
    end do
    do i=2,n
      key=order(i);j=i-1
      do while(j>=1)
        if(.not.name_less(grid%axes(key)%name,grid%axes(order(j))%name)) exit
        order(j+1)=order(j);j=j-1
      end do
      order(j+1)=key
    end do
    do i=2,n
      call require(grid%axes(order(i))%name/=grid%axes(order(i-1))%name.or. &
        len(grid%axes(order(i))%name)/=len(grid%axes(order(i-1))%name),'parameter axis names must be unique')
    end do
  end function
  logical function name_less(a,b) result(less)
    character(*), intent(in) :: a,b
    integer :: i
    do i=1,min(len(a),len(b))
      if(iachar(a(i:i))==iachar(b(i:i))) cycle
      less=iachar(a(i:i))<iachar(b(i:i));return
    end do
    less=len(a)<len(b)
  end function
  subroutine validate_value(value)
    type(parameter_value), intent(in) :: value
    call require(value%kind>=1.and.value%kind<=17,'parameter value has invalid kind')
    if(value%kind==4) call require(allocated(value%text),'parameter text is unallocated')
    if(value%kind==6) call require(allocated(value%vector),'parameter vector is unallocated')
    if(value%kind==7) call require(allocated(value%kernel),'parameter GP kernel is unallocated')
    if(value%kind==8) call require(allocated(value%matrix),'parameter matrix is unallocated')
    if(value%kind==9) call require(allocated(value%distance),'parameter DistanceMetric is unallocated')
    if(value%kind==10) call require(allocated(value%neighbor_parameters),'parameter neighbor metric parameters are unallocated')
    if(value%kind==11) call require(associated(value%callback),'parameter metric callback is unassociated')
    if(value%kind==12) call require(associated(value%connectivity_callback),'parameter connectivity callback is unassociated')
    if(value%kind==13) call require(allocated(value%sparse),'parameter CSR matrix is unallocated')
    if(value%kind==14) call require(associated(value%pooling_function),'parameter pooling callback is unassociated')
    if(value%kind==15) call require(associated(value%matrix_metric_function),'parameter matrix metric callback is unassociated')
    if(value%kind==16) call require(allocated(value%clusterer),'parameter clusterer box is unallocated')
    if(value%kind==17) call require(associated(value%affinity_function),'parameter affinity callback is unassociated')
  end subroutine
  integer function grid_length(self) result(total)
    class(parameter_grid), intent(in) :: self
    integer, allocatable :: order(:)
    integer :: i,width
    order=sorted_axes(self,.false.);total=1
    do i=1,size(order)
      width=size(self%axes(order(i))%values)
      call require(total<=huge(1)/width,'parameter grid size exceeds native integer range')
      total=total*width
    end do
  end function
  function grid_item(self,index) result(candidate)
    class(parameter_grid), intent(in) :: self
    integer, intent(in) :: index
    type(parameter_set) :: candidate
    integer, allocatable :: order(:)
    integer :: j,width,pick,offset
    call require(index>=1.and.index<=self%length(),'parameter grid index out of bounds')
    order=sorted_axes(self,.false.);allocate(candidate%items(size(order)));offset=index-1
    do j=size(order),1,-1
      associate(axis=>self%axes(order(j)))
        width=size(axis%values);pick=modulo(offset,width)+1;offset=offset/width
        candidate%items(j)%name=axis%name;candidate%items(j)%value=axis%values(pick)
      end associate
    end do
  end function
  function enumerate_grid(self) result(candidates)
    class(parameter_grid), intent(in) :: self
    type(parameter_set), allocatable :: candidates(:)
    integer :: i
    allocate(candidates(self%length()))
    do i=1,size(candidates)
      candidates(i)=self%at(i)
    end do
  end function
  function enumerate_grids(grids) result(candidates)
    type(parameter_grid), intent(in) :: grids(:)
    type(parameter_set), allocatable :: candidates(:),part(:)
    integer :: i
    allocate(candidates(0))
    do i=1,size(grids)
      part=grids(i)%enumerate()
      call require(size(part)<=huge(1)-size(candidates),'parameter grid size exceeds native integer range')
      candidates=[candidates,part]
    end do
  end function
  function sample_parameters(grids,n_iter,random_state) result(candidates)
    type(parameter_grid), intent(in) :: grids(:)
    integer, intent(in) :: n_iter,random_state
    type(parameter_set), allocatable :: candidates(:)
    type(legacy_random_state) :: rng
    integer, allocatable :: order(:),indices(:),pool(:),counts(:)
    integer :: i,j,k,n,total,pick,temporary
    real(dp) :: ratio
    logical :: all_lists
    call require(n_iter>0,'ParameterSampler n_iter must be positive')
    call require(size(grids)>0,'ParameterSampler requires at least one grid')
    call rng%seed(random_state);all_lists=.true.
    do i=1,size(grids)
      order=sorted_axes(grids(i),.true.)
      do j=1,size(order)
        if(associated(grids(i)%axes(order(j))%rvs)) all_lists=.false.
      end do
    end do
    if(all_lists) then
      allocate(counts(size(grids)));total=0
      do i=1,size(grids)
        counts(i)=grids(i)%length()
        call require(counts(i)<=huge(1)-total,'parameter grid size exceeds native integer range')
        total=total+counts(i)
      end do
      n=min(n_iter,total);allocate(indices(n))
      ratio=real(n,dp)/total
      if(ratio>.01_dp.and.ratio<.99_dp) then
        pool=[(i,i=1,total)]
        do i=total,2,-1
          pick=rng%integer_index(i);temporary=pool(i);pool(i)=pool(pick);pool(pick)=temporary
        end do
        indices=pool(:n)
      else if(ratio<.2_dp) then
        do i=1,n
          do
            pick=rng%integer_index(total)
            if(.not.any(indices(:i-1)==pick)) exit
          end do
          indices(i)=pick
        end do
      else
        indices=[(i,i=1,n)]
        do i=n+1,total
          pick=rng%integer_index(i)
          if(pick<=n) indices(pick)=i
        end do
      end if
      allocate(candidates(n))
      do i=1,n
        pick=indices(i);k=1
        do while(pick>counts(k))
          pick=pick-counts(k);k=k+1
        end do
        candidates(i)=grids(k)%at(pick)
      end do
    else
      allocate(candidates(n_iter))
      do i=1,n_iter
        k=rng%integer_index(size(grids));order=sorted_axes(grids(k),.true.)
        allocate(candidates(i)%items(size(order)))
        do j=1,size(order)
          associate(axis=>grids(k)%axes(order(j)))
            candidates(i)%items(j)%name=axis%name
            if(associated(axis%rvs)) then
              candidates(i)%items(j)%value=axis%rvs(rng)
              call validate_value(candidates(i)%items(j)%value)
            else
              pick=rng%integer_index(size(axis%values));candidates(i)%items(j)%value=axis%values(pick)
            end if
          end associate
        end do
      end do
    end if
  end function
end module
