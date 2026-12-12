! Covariance contracts from sklearn 1.6.1 gaussian_process/kernels.py (BSD-3-Clause).
! Flat expression storage and native interfaces are original MIT contributions.
module sklearn_gp_kernels
  use sklearn_common, only: dp,require,check_x
  use sklearn_bessel_k, only: log_besselk
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan,ieee_value,ieee_negative_inf
  implicit none
  private
  public :: gp_kernel,rbf_covariance,matern_covariance,rational_quadratic_covariance
  public :: periodic_covariance,dot_product_covariance,constant_covariance,white_covariance
  public :: operator(+),operator(*),operator(**)
  public :: gp_kernel_parameter
  ! Internal construction bridge; the public factory lives in sklearn_gp_pairwise.
  public :: make_pairwise_covariance,gp_pairwise_row
  abstract interface
    function gp_pairwise_row(x,y,gamma)result(value)
      import dp
      real(dp),intent(in)::x(:),y(:),gamma
      real(dp)::value
    end function
    function gp_pairwise_matrix(x,y,metric,gamma,degree,coef0,callback)result(values)
      import dp,gp_pairwise_row
      real(dp),intent(in)::x(:,:)
      real(dp),optional,intent(in)::y(:,:)
      character(*),intent(in)::metric
      real(dp),intent(in)::gamma,degree,coef0
      procedure(gp_pairwise_row),optional::callback
      real(dp),allocatable::values(:,:)
    end function
  end interface
  type :: kernel_node
    integer :: kind=1,left=0,right=0
    real(dp) :: first=1,nu=1.5_dp,exponent=1
    real(dp), allocatable :: lengths(:)
    logical :: fixed(2)=.false.
    character(:),allocatable::metric
    real(dp)::degree=3,coef0=1
    procedure(gp_pairwise_matrix),pointer,nopass::pairwise=>null()
    procedure(gp_pairwise_row),pointer,nopass::callback=>null()
  end type
  type :: gp_kernel
    private
    type(kernel_node), allocatable :: nodes(:)
    real(dp), allocatable :: log_bounds(:,:)
  contains
    procedure :: matrix=>kernel_matrix
    procedure :: diag=>kernel_diag
    procedure :: gradient=>kernel_gradient
    procedure :: n_dims=>kernel_dimensions
    procedure :: theta=>kernel_theta
    procedure :: with_theta=>kernel_with_theta
    procedure :: is_set=>kernel_is_set
    procedure :: bounds=>kernel_bounds
    procedure :: with_bounds=>kernel_with_bounds
    procedure :: with_parameter=>kernel_with_parameter
    procedure :: with_parameter_bounds=>kernel_with_parameter_bounds
    procedure :: with_child=>kernel_with_child
    procedure :: with_parameters=>kernel_with_parameters
    procedure :: is_stationary=>kernel_is_stationary
    procedure :: requires_vector_input=>kernel_vector_input
  end type
  type :: gp_kernel_parameter
    character(:),allocatable::name,text
    integer::kind=0
    real(dp)::scalar=0
    real(dp),allocatable::vector(:),matrix(:,:)
    type(gp_kernel),allocatable::child
  end type
  type :: bound_state
    logical::fixed=.false.,logged=.false.,valid=.true.
    real(dp),allocatable::values(:,:)
  end type
  type :: kernel_state
    type(kernel_node)::data
    type(bound_state)::bounds(2)
    logical::valid(5)=.true.
  end type
  type :: evaluation
    real(dp), allocatable :: value(:,:),gradient(:,:,:)
  end type
  interface rbf_covariance
    module procedure rbf_scalar,rbf_vector
  end interface
  interface matern_covariance
    module procedure matern_scalar,matern_vector
  end interface
  interface operator(+)
    module procedure kernel_sum,kernel_sum_scalar,scalar_sum_kernel
  end interface
  interface operator(*)
    module procedure kernel_product,kernel_product_scalar,scalar_product_kernel
  end interface
  interface operator(**)
    module procedure kernel_power,kernel_power_integer
  end interface
contains
  function make_pairwise_covariance(evaluator,metric,gamma,fixed,degree,coef0,callback)result(kernel)
    procedure(gp_pairwise_matrix)::evaluator
    character(*),intent(in)::metric
    real(dp),intent(in)::gamma,degree,coef0
    logical,intent(in)::fixed
    procedure(gp_pairwise_row),optional::callback
    type(gp_kernel)::kernel
    call check_positive(gamma,'gamma',zero=.true.)
    allocate(kernel%nodes(1));kernel%nodes(1)%kind=11
    kernel%nodes(1)%first=gamma;kernel%nodes(1)%fixed(1)=fixed
    kernel%nodes(1)%metric=metric;kernel%nodes(1)%degree=degree;kernel%nodes(1)%coef0=coef0
    kernel%nodes(1)%pairwise=>evaluator
    if(present(callback))kernel%nodes(1)%callback=>callback
  end function
  function pairwise_values(node,x,y,gamma)result(values)
    type(kernel_node),intent(in)::node
    real(dp),intent(in)::x(:,:),gamma
    real(dp),optional,intent(in)::y(:,:)
    real(dp),allocatable::values(:,:)
    call require(associated(node%pairwise),'GP pairwise evaluator is unassociated')
    if(associated(node%callback))then
      values=node%pairwise(x,y,node%metric,gamma,node%degree,node%coef0,node%callback)
    else
      values=node%pairwise(x,y,node%metric,gamma,node%degree,node%coef0)
    endif
  end function
  logical function kernel_is_stationary(self) result(stationary)
    class(gp_kernel),intent(in)::self
    integer::i
    call require(self%is_set(),'GP kernel is empty')
    stationary=.not.any(self%nodes%kind==5)
    do i=1,size(self%nodes)
      if(self%nodes(i)%kind==11)stationary=stationary.and.self%nodes(i)%metric=='rbf'
    enddo
  end function
  logical function kernel_vector_input(self) result(required)
    class(gp_kernel),intent(in)::self
    call require(self%is_set(),'GP kernel is empty')
    required=any(self%nodes%kind<=5.or.self%nodes%kind==11)
  end function
  subroutine group_widths(node,widths,groups)
    type(kernel_node),intent(in)::node
    integer,intent(out)::widths(2),groups
    widths=1;groups=0
    select case(node%kind)
    case(1,2);groups=1;widths(1)=size(node%lengths)
    case(3,4);groups=2
    case(5:7,11);groups=1
    end select
  end subroutine
  subroutine append_state(pool,kernel,root)
    type(kernel_state),allocatable,intent(inout)::pool(:)
    type(gp_kernel),intent(in)::kernel
    integer,intent(out)::root
    type(kernel_state),allocatable::added(:)
    real(dp),allocatable::limits(:,:)
    integer::i,g,groups,widths(2),offset,n,base
    call require(kernel%is_set(),'GP child replacement requires configured kernels')
    if(.not.allocated(pool))allocate(pool(0))
    base=size(pool);allocate(added(size(kernel%nodes)));limits=kernel%bounds();offset=0
    do i=1,size(added)
      added(i)%data=kernel%nodes(i)
      if(added(i)%data%left>0)added(i)%data%left=added(i)%data%left+base
      if(added(i)%data%right>0)added(i)%data%right=added(i)%data%right+base
      call group_widths(kernel%nodes(i),widths,groups)
      do g=1,groups
        added(i)%bounds(g)%fixed=kernel%nodes(i)%fixed(g);added(i)%bounds(g)%logged=.true.
        n=merge(0,widths(g),kernel%nodes(i)%fixed(g))
        if(n>0)then
          added(i)%bounds(g)%values=limits(offset+1:offset+n,:)
          if(all(added(i)%bounds(g)%values==spread(limits(offset+1,:),1,n))) &
            added(i)%bounds(g)%values=limits(offset+1:offset+1,:)
        endif
        offset=offset+n
      enddo
    enddo
    pool=[pool,added];root=base+size(added)
  end subroutine
  integer function attribute_code(kind,name)result(code)
    integer,intent(in)::kind
    character(*),intent(in)::name
    code=0
    select case(kind)
    case(1:4)
      if(name=='length_scale')code=1
      if(name=='length_scale_bounds')then
        code=11;if(kind==3)code=12
      endif
      if(kind==2.and.name=='nu')code=3
      if(kind==3.and.name=='alpha')code=2
      if(kind==3.and.name=='alpha_bounds')code=11
      if(kind==4.and.name=='periodicity')code=2
      if(kind==4.and.name=='periodicity_bounds')code=12
    case(5)
      if(name=='sigma_0')code=2
      if(name=='sigma_0_bounds')code=11
    case(6)
      if(name=='constant_value')code=2
      if(name=='constant_value_bounds')code=11
    case(7)
      if(name=='noise_level')code=2
      if(name=='noise_level_bounds')code=11
    case(8,9)
      if(name=='k1')code=21
      if(name=='k2')code=22
    case(10)
      if(name=='kernel')code=21
      if(name=='exponent')code=4
    case(11)
      if(name=='gamma')code=2
      if(name=='gamma_bounds')code=11
      if(name=='metric')code=5
    end select
  end function
  subroutine state_attribute(pool,root,update)
    type(kernel_state),allocatable,intent(inout)::pool(:)
    integer,intent(in)::root
    type(gp_kernel_parameter),intent(in)::update
    real(dp),allocatable::numbers(:)
    integer::code,g,new_root
    logical::numeric
    code=attribute_code(pool(root)%data%kind,update%name)
    call require(code>0,'unknown GP kernel parameter')
    if(code==5)then
      pool(root)%valid(5)=update%kind==4
      if(update%kind==4)then
        pool(root)%data%metric=update%text;nullify(pool(root)%data%callback)
      endif
    else if(code>=21)then
      new_root=0
      if(update%kind==7)then
        call require(allocated(update%child),'GP child replacement is unallocated');call append_state(pool,update%child,new_root)
      endif
      if(code==21)pool(root)%data%left=new_root
      if(code==22)pool(root)%data%right=new_root
    else if(code>=11)then
      g=code-10;pool(root)%bounds(g)%logged=.false.;pool(root)%bounds(g)%valid=.true.
      pool(root)%bounds(g)%fixed=.false.
      select case(update%kind)
      case(4)
        pool(root)%bounds(g)%fixed=update%text=='fixed';pool(root)%bounds(g)%valid=pool(root)%bounds(g)%fixed
      case(6);pool(root)%bounds(g)%values=reshape(update%vector,[1,size(update%vector)])
      case(8);pool(root)%bounds(g)%values=update%matrix
      case(1,2);pool(root)%bounds(g)%values=reshape([update%scalar],[1,1])
      case default;pool(root)%bounds(g)%valid=.false.
      end select
    else
      numeric=.true.
      select case(update%kind)
      case(1,2);numbers=[update%scalar]
      case(6);numbers=update%vector
      case default;numeric=.false.
      end select
      pool(root)%valid(code)=numeric
      if(.not.numeric)return
      if(code==1)then
        pool(root)%data%lengths=numbers
      else
        pool(root)%valid(code)=size(numbers)==1;if(size(numbers)/=1)return
        select case(code)
        case(2);pool(root)%data%first=numbers(1)
        case(3);pool(root)%data%nu=numbers(1)
        case(4);pool(root)%data%exponent=numbers(1)
        end select
      endif
    endif
  end subroutine
  recursive subroutine apply_state(pool,root,updates)
    type(kernel_state),allocatable,intent(inout)::pool(:)
    integer,intent(in)::root
    type(gp_kernel_parameter),intent(in)::updates(:)
    type(gp_kernel_parameter)::single(1)
    integer::i,separator,left,right,child,code
    character(:),allocatable::part
    call require(root>0,'GP kernel child is not configured')
    ! sklearn 1.6.1 Kernel.set_params snapshots its direct children per call.
    left=pool(root)%data%left;right=pool(root)%data%right
    do i=1,size(updates)
      separator=index(updates(i)%name,'__')
      if(separator==0)then
        call state_attribute(pool,root,updates(i))
      else
        call require(separator>1.and.separator+1<len(updates(i)%name),'invalid nested GP kernel parameter')
        part=updates(i)%name(:separator-1);code=attribute_code(pool(root)%data%kind,part)
        call require(code==21.or.code==22,'GP kernel leaf has no nested child')
        child=left;if(code==22)child=right
        single(1)=updates(i);single(1)%name=updates(i)%name(separator+2:)
        call apply_state(pool,child,single)
      endif
    enddo
  end subroutine
  recursive function materialize_state(pool,root)result(kernel)
    type(kernel_state),intent(in)::pool(:)
    integer,intent(in)::root
    type(gp_kernel)::kernel,left,right
    real(dp),allocatable::limits(:,:),part(:,:),joined(:,:)
    integer::groups,widths(2),g,i,j,n,row
    call require(root>0,'GP kernel child is not configured')
    call require(all(pool(root)%valid),'GP kernel numeric parameter has invalid type')
    select case(pool(root)%data%kind)
    case(8,9)
      left=materialize_state(pool,pool(root)%data%left);right=materialize_state(pool,pool(root)%data%right)
      kernel=combine(left,right,pool(root)%data%kind)
    case(10)
      left=materialize_state(pool,pool(root)%data%left);kernel=kernel_power(left,pool(root)%data%exponent)
    case default
      allocate(kernel%nodes(1));kernel%nodes(1)=pool(root)%data
      if(kernel%nodes(1)%kind<=4)then
        call require(size(kernel%nodes(1)%lengths)>0.and.all(ieee_is_finite(kernel%nodes(1)%lengths)), &
          'GP length scales must be finite and nonempty')
        call require(all(kernel%nodes(1)%lengths>0),'GP length scales must be positive')
        if(kernel%nodes(1)%kind>=3)call require(size(kernel%nodes(1)%lengths)==1,'GP kernel requires a scalar length_scale')
      endif
      if(kernel%nodes(1)%kind==2)call require(.not.ieee_is_nan(kernel%nodes(1)%nu).and.kernel%nodes(1)%nu>0,'GP kernel nu must be positive')
      if(kernel%nodes(1)%kind>=3)call check_positive(kernel%nodes(1)%first,'value',zero=kernel%nodes(1)%kind>=5)
      call group_widths(kernel%nodes(1),widths,groups);allocate(limits(0,2))
      do g=1,groups
        kernel%nodes(1)%fixed(g)=pool(root)%bounds(g)%fixed;if(pool(root)%bounds(g)%fixed)cycle
        call require(pool(root)%bounds(g)%valid,'GP bounds text must be fixed')
        call require(allocated(pool(root)%bounds(g)%values),'GP named bounds are unallocated')
        call require(size(pool(root)%bounds(g)%values,2)==2,'GP named bounds require two columns')
        n=size(pool(root)%bounds(g)%values,1)
        call require(n==1.or.n==widths(g),'GP named bounds row count mismatch');allocate(part(widths(g),2))
        do i=1,widths(g)
          row=min(i,n)
          do j=1,2
            if(pool(root)%bounds(g)%logged)then
              part(i,j)=pool(root)%bounds(g)%values(row,j)
            else
              call require(.not.ieee_is_nan(pool(root)%bounds(g)%values(row,j)).and.pool(root)%bounds(g)%values(row,j)>=0, &
                'GP named bounds must be nonnegative and not NaN')
              if(pool(root)%bounds(g)%values(row,j)==0)then
                part(i,j)=ieee_value(0._dp,ieee_negative_inf)
              else
                part(i,j)=log(pool(root)%bounds(g)%values(row,j))
              endif
            endif
          enddo
        enddo
        allocate(joined(size(limits,1)+size(part,1),2))
        joined(:size(limits,1),:)=limits;joined(size(limits,1)+1:,:)=part;call move_alloc(joined,limits)
        deallocate(part)
      enddo
      kernel=kernel%with_bounds(limits)
    end select
  end function
  function kernel_with_parameters(self,updates)result(kernel)
    class(gp_kernel),intent(in)::self
    type(gp_kernel_parameter),intent(in)::updates(:)
    type(gp_kernel)::kernel
    type(kernel_state),allocatable::pool(:)
    integer::root
    call append_state(pool,self,root);call apply_state(pool,root,updates);kernel=materialize_state(pool,root)
  end function
  subroutine parameter_location(self,name,node,leaf)
    class(gp_kernel),intent(in)::self
    character(*),intent(in)::name
    integer,intent(out)::node
    character(:),allocatable,intent(out)::leaf
    integer::start,separator
    character(:),allocatable::part
    call require(self%is_set(),'cannot set a parameter on an empty GP kernel')
    call require(len_trim(name)>0,'GP kernel parameter name is empty')
    node=size(self%nodes);start=1
    do
      separator=index(name(start:),'__');if(separator==0)exit
      call require(separator>1,'invalid nested GP kernel parameter');part=name(start:start+separator-2)
      select case(self%nodes(node)%kind)
      case(8,9)
        call require(part=='k1'.or.part=='k2','unknown GP kernel child')
        if(part=='k1')then
          node=self%nodes(node)%left
        else
          node=self%nodes(node)%right
        endif
      case(10)
        call require(part=='kernel','unknown GP power kernel child');node=self%nodes(node)%left
      case default
        call require(.false.,'GP kernel leaf has no nested child')
      end select
      start=start+separator+1;call require(start<=len(name),'invalid nested GP kernel parameter')
    enddo
    leaf=name(start:)
  end subroutine
  recursive function extract_node(self,node)result(value)
    class(gp_kernel),intent(in)::self
    integer,intent(in)::node
    type(gp_kernel)::value,left,right
    real(dp),allocatable::bounds(:,:)
    integer::i,offset,n
    select case(self%nodes(node)%kind)
    case(8,9)
      left=extract_node(self,self%nodes(node)%left);right=extract_node(self,self%nodes(node)%right)
      value=combine(left,right,self%nodes(node)%kind)
    case(10)
      left=extract_node(self,self%nodes(node)%left);value=kernel_power(left,self%nodes(node)%exponent)
    case default
      allocate(value%nodes(1));value%nodes(1)=self%nodes(node);offset=0
      do i=1,node-1
        offset=offset+leaf_dimensions(self%nodes(i))
      enddo
      n=leaf_dimensions(self%nodes(node));bounds=self%bounds();value%log_bounds=bounds(offset+1:offset+n,:)
    end select
  end function
  recursive function replace_child(self,node,path,child)result(value)
    class(gp_kernel),intent(in)::self
    integer,intent(in)::node
    character(*),intent(in)::path
    type(gp_kernel),intent(in)::child
    type(gp_kernel)::value,left,right
    character(:),allocatable::part,tail
    integer::separator
    if(len(path)==0)then
      value=child;return
    endif
    separator=index(path,'__');part=path;tail=''
    if(separator>0)then
      call require(separator>1.and.separator+1<len(path),'invalid nested GP kernel child')
      part=path(:separator-1);tail=path(separator+2:)
    endif
    select case(self%nodes(node)%kind)
    case(8,9)
      call require(part=='k1'.or.part=='k2','unknown GP kernel child')
      if(part=='k1')then
        left=replace_child(self,self%nodes(node)%left,tail,child);right=extract_node(self,self%nodes(node)%right)
      else
        left=extract_node(self,self%nodes(node)%left);right=replace_child(self,self%nodes(node)%right,tail,child)
      endif
      value=combine(left,right,self%nodes(node)%kind)
    case(10)
      call require(part=='kernel','unknown GP power kernel child')
      left=replace_child(self,self%nodes(node)%left,tail,child);value=kernel_power(left,self%nodes(node)%exponent)
    case default
      call require(.false.,'GP kernel leaf has no nested child')
    end select
  end function
  function kernel_with_child(self,name,child)result(kernel)
    class(gp_kernel),intent(in)::self
    character(*),intent(in)::name
    type(gp_kernel),intent(in)::child
    type(gp_kernel)::kernel
    call require(self%is_set().and.child%is_set(),'GP child replacement requires configured kernels')
    call require(len_trim(name)>0,'GP kernel child name is empty')
    kernel=replace_child(self,size(self%nodes),name,child)
  end function
  function kernel_with_parameter_bounds(self,name,bounds,fixed)result(kernel)
    class(gp_kernel),intent(in)::self
    character(*),intent(in)::name
    real(dp),intent(in)::bounds(:,:)
    logical,optional,intent(in)::fixed
    type(gp_kernel)::kernel
    character(:),allocatable::leaf
    real(dp),allocatable::old(:,:),updated(:,:),group(:,:)
    integer::node,flag,width,before,offset,old_count,new_count,i,j
    logical::freeze
    call parameter_location(self,name,node,leaf)
    call require(len(leaf)>7,'unknown GP kernel bounds parameter')
    call require(leaf(len(leaf)-6:)=='_bounds','unknown GP kernel bounds parameter')
    leaf=leaf(:len(leaf)-7);flag=1;before=0;width=1
    select case(self%nodes(node)%kind)
    case(1,2)
      call require(leaf=='length_scale','unknown GP length kernel bounds');width=size(self%nodes(node)%lengths)
    case(3)
      call require(leaf=='alpha'.or.leaf=='length_scale','unknown GP rational quadratic bounds')
      if(leaf=='length_scale')flag=2
    case(4)
      call require(leaf=='length_scale'.or.leaf=='periodicity','unknown GP periodic kernel bounds')
      if(leaf=='periodicity')flag=2
    case(5);call require(leaf=='sigma_0','unknown GP dot-product bounds')
    case(6);call require(leaf=='constant_value','unknown GP constant bounds')
    case(7);call require(leaf=='noise_level','unknown GP white bounds')
    case(11);call require(leaf=='gamma','unknown GP pairwise bounds')
    case default;call require(.false.,'GP operator has no hyperparameter bounds')
    end select
    if(flag==2.and..not.self%nodes(node)%fixed(1))before=1
    offset=before
    do i=1,node-1
      offset=offset+leaf_dimensions(self%nodes(i))
    enddo
    freeze=.false.;if(present(fixed))freeze=fixed
    old_count=merge(0,width,self%nodes(node)%fixed(flag));new_count=merge(0,width,freeze)
    old=self%bounds();allocate(updated(size(old,1)-old_count+new_count,2))
    updated(:offset,:)=old(:offset,:);updated(offset+new_count+1:,:)=old(offset+old_count+1:,:)
    if(.not.freeze)then
      call require(size(bounds,2)==2,'GP named bounds require two columns')
      call require(size(bounds,1)==1.or.size(bounds,1)==width,'GP named bounds row count mismatch')
      call require(.not.any(ieee_is_nan(bounds)).and.all(bounds>=0),'GP named bounds must be nonnegative and not NaN')
      allocate(group(width,2))
      do i=1,width
        do j=1,2
          if(bounds(min(i,size(bounds,1)),j)==0)then
            group(i,j)=ieee_value(0._dp,ieee_negative_inf)
          else
            group(i,j)=log(bounds(min(i,size(bounds,1)),j))
          endif
        enddo
      enddo
      updated(offset+1:offset+new_count,:)=group
    endif
    kernel=self;kernel%nodes(node)%fixed(flag)=freeze;kernel=kernel%with_bounds(updated)
  end function
  function kernel_with_parameter(self,name,values)result(kernel)
    class(gp_kernel),intent(in)::self
    character(*),intent(in)::name
    real(dp),intent(in)::values(:)
    type(gp_kernel)::kernel
    real(dp),allocatable::old_bounds(:,:)
    integer::node,old_dim,new_dim,offset,i
    character(:),allocatable::leaf
    call parameter_location(self,name,node,leaf)
    kernel=self;old_dim=leaf_dimensions(kernel%nodes(node));offset=0
    do i=1,node-1
      offset=offset+leaf_dimensions(kernel%nodes(i))
    enddo
    select case(leaf)
    case('length_scale')
      call require(any(kernel%nodes(node)%kind==[1,2,3,4]),'GP kernel has no length_scale')
      call require(size(values)>0.and.all(ieee_is_finite(values)),'GP length scales must be finite and nonempty')
      call require(all(values>0),'GP length scales must be positive')
      if(any(kernel%nodes(node)%kind==[3,4]))call require(size(values)==1,'GP kernel requires a scalar length_scale')
      kernel%nodes(node)%lengths=values
    case('nu')
      call require(kernel%nodes(node)%kind==2.and.size(values)==1,'GP kernel has no scalar nu')
      call require(.not.ieee_is_nan(values(1)).and.values(1)>0,'GP kernel nu must be positive')
      kernel%nodes(node)%nu=values(1)
    case('alpha','periodicity','sigma_0','constant_value','noise_level','gamma')
      call require(size(values)==1,'GP kernel parameter must be scalar')
      select case(leaf)
      case('alpha');call require(kernel%nodes(node)%kind==3,'GP kernel has no alpha')
      case('periodicity');call require(kernel%nodes(node)%kind==4,'GP kernel has no periodicity')
      case('sigma_0');call require(kernel%nodes(node)%kind==5,'GP kernel has no sigma_0')
      case('constant_value');call require(kernel%nodes(node)%kind==6,'GP kernel has no constant_value')
      case('noise_level');call require(kernel%nodes(node)%kind==7,'GP kernel has no noise_level')
      case('gamma');call require(kernel%nodes(node)%kind==11,'GP kernel has no gamma')
      end select
      call check_positive(values(1),leaf,zero=kernel%nodes(node)%kind>=5)
      kernel%nodes(node)%first=values(1)
    case('exponent')
      call require(kernel%nodes(node)%kind==10.and.size(values)==1,'GP kernel has no scalar exponent')
      call require(ieee_is_finite(values(1)),'GP kernel exponent must be finite');kernel%nodes(node)%exponent=values(1)
    case default
      call require(.false.,'unknown GP kernel parameter')
    end select
    new_dim=leaf_dimensions(kernel%nodes(node))
    if(allocated(self%log_bounds).and.old_dim/=new_dim)then
      old_bounds=self%bounds()
      call require(all(old_bounds(offset+1:offset+old_dim,:)==spread(old_bounds(offset+1,:),1,old_dim)), &
        'GP ARD dimension change requires broadcast bounds')
      deallocate(kernel%log_bounds);allocate(kernel%log_bounds(size(old_bounds,1)-old_dim+new_dim,2))
      kernel%log_bounds(:offset,:)=old_bounds(:offset,:)
      kernel%log_bounds(offset+1:offset+new_dim,:)=spread(old_bounds(offset+1,:),1,new_dim)
      kernel%log_bounds(offset+new_dim+1:,:)=old_bounds(offset+old_dim+1:,:)
    endif
  end function
  logical function kernel_is_set(self)
    class(gp_kernel), intent(in) :: self
    kernel_is_set=allocated(self%nodes)
  end function
  subroutine check_positive(value,name,zero)
    real(dp), intent(in) :: value
    character(*), intent(in) :: name
    logical, optional, intent(in) :: zero
    call require(ieee_is_finite(value),'GP kernel '//name//' must be finite')
    if(present(zero)) then
      if(zero) then
        call require(value>=0,'GP kernel '//name//' must be nonnegative');return
      end if
    end if
    call require(value>0,'GP kernel '//name//' must be positive')
  end subroutine
  function length_kernel(kind,lengths,fixed) result(kernel)
    integer, intent(in) :: kind
    real(dp), intent(in) :: lengths(:)
    logical, optional, intent(in) :: fixed
    type(gp_kernel) :: kernel
    call require(size(lengths)>0,'GP kernel lengths must be nonempty')
    call require(all(ieee_is_finite(lengths)),'GP kernel lengths must be finite')
    call require(all(lengths>0),'GP kernel lengths must be positive')
    allocate(kernel%nodes(1));kernel%nodes(1)%kind=kind;kernel%nodes(1)%lengths=lengths
    if(present(fixed)) kernel%nodes(1)%fixed(1)=fixed
  end function
  function rbf_scalar(length_scale,fixed) result(kernel)
    real(dp), optional, intent(in) :: length_scale
    logical, optional, intent(in) :: fixed
    type(gp_kernel) :: kernel
    real(dp) :: length
    length=1;if(present(length_scale)) length=length_scale
    kernel=length_kernel(1,[length],fixed)
  end function
  function rbf_vector(length_scale,fixed) result(kernel)
    real(dp), intent(in) :: length_scale(:)
    logical, optional, intent(in) :: fixed
    type(gp_kernel) :: kernel
    kernel=length_kernel(1,length_scale,fixed)
  end function
  function matern_scalar(length_scale,nu,fixed) result(kernel)
    real(dp), optional, intent(in) :: length_scale,nu
    logical, optional, intent(in) :: fixed
    type(gp_kernel) :: kernel
    real(dp) :: length
    length=1;if(present(length_scale)) length=length_scale
    kernel=length_kernel(2,[length],fixed)
    if(present(nu)) kernel%nodes(1)%nu=nu
    call require(.not.ieee_is_nan(kernel%nodes(1)%nu),'GP kernel nu must not be NaN')
    call require(kernel%nodes(1)%nu>0,'GP kernel nu must be positive')
  end function
  function matern_vector(length_scale,nu,fixed) result(kernel)
    real(dp), intent(in) :: length_scale(:)
    real(dp), optional, intent(in) :: nu
    logical, optional, intent(in) :: fixed
    type(gp_kernel) :: kernel
    kernel=length_kernel(2,length_scale,fixed)
    if(present(nu)) kernel%nodes(1)%nu=nu
    call require(.not.ieee_is_nan(kernel%nodes(1)%nu),'GP kernel nu must not be NaN')
    call require(kernel%nodes(1)%nu>0,'GP kernel nu must be positive')
  end function
  function rational_quadratic_covariance(length_scale,alpha,fixed_length,fixed_alpha) result(kernel)
    real(dp), optional, intent(in) :: length_scale,alpha
    logical, optional, intent(in) :: fixed_length,fixed_alpha
    type(gp_kernel) :: kernel
    real(dp) :: length,a
    length=1;a=1
    if(present(length_scale)) length=length_scale
    if(present(alpha)) a=alpha
    kernel=length_kernel(3,[length]);kernel%nodes(1)%first=a
    call check_positive(a,'alpha')
    if(present(fixed_alpha)) kernel%nodes(1)%fixed(1)=fixed_alpha
    if(present(fixed_length)) kernel%nodes(1)%fixed(2)=fixed_length
  end function
  function periodic_covariance(length_scale,periodicity,fixed_length,fixed_periodicity) result(kernel)
    real(dp), optional, intent(in) :: length_scale,periodicity
    logical, optional, intent(in) :: fixed_length,fixed_periodicity
    type(gp_kernel) :: kernel
    real(dp) :: length,period
    length=1;period=1
    if(present(length_scale)) length=length_scale
    if(present(periodicity)) period=periodicity
    kernel=length_kernel(4,[length]);kernel%nodes(1)%first=period
    call check_positive(period,'periodicity')
    if(present(fixed_length)) kernel%nodes(1)%fixed(1)=fixed_length
    if(present(fixed_periodicity)) kernel%nodes(1)%fixed(2)=fixed_periodicity
  end function
  function simple_kernel(kind,value,fixed) result(kernel)
    integer, intent(in) :: kind
    real(dp), intent(in) :: value
    logical, optional, intent(in) :: fixed
    type(gp_kernel) :: kernel
    call check_positive(value,'value',zero=.true.)
    allocate(kernel%nodes(1));kernel%nodes(1)%kind=kind;kernel%nodes(1)%first=value
    if(present(fixed)) kernel%nodes(1)%fixed(1)=fixed
  end function
  function dot_product_covariance(sigma_0,fixed) result(kernel)
    real(dp), optional, intent(in) :: sigma_0
    logical, optional, intent(in) :: fixed
    type(gp_kernel) :: kernel
    real(dp) :: value
    value=1;if(present(sigma_0)) value=sigma_0
    kernel=simple_kernel(5,value,fixed)
  end function
  function constant_covariance(constant_value,fixed) result(kernel)
    real(dp), optional, intent(in) :: constant_value
    logical, optional, intent(in) :: fixed
    type(gp_kernel) :: kernel
    real(dp) :: value
    value=1;if(present(constant_value)) value=constant_value
    kernel=simple_kernel(6,value,fixed)
  end function
  function white_covariance(noise_level,fixed) result(kernel)
    real(dp), optional, intent(in) :: noise_level
    logical, optional, intent(in) :: fixed
    type(gp_kernel) :: kernel
    real(dp) :: value
    value=1;if(present(noise_level)) value=noise_level
    kernel=simple_kernel(7,value,fixed)
  end function
  function combine(a,b,kind) result(kernel)
    type(gp_kernel), intent(in) :: a,b
    integer, intent(in) :: kind
    type(gp_kernel) :: kernel
    type(kernel_node) :: root
    integer :: i,n,m
    call require(a%is_set().and.b%is_set(),'GP kernel expression contains an empty child')
    n=size(a%nodes);m=size(b%nodes);root%kind=kind;root%left=n;root%right=n+m
    kernel%nodes=[a%nodes,b%nodes,root]
    allocate(kernel%log_bounds(a%n_dims()+b%n_dims(),2))
    kernel%log_bounds(:a%n_dims(),:)=a%bounds()
    kernel%log_bounds(a%n_dims()+1:,:)=b%bounds()
    do i=n+1,n+m
      if(kernel%nodes(i)%left>0) kernel%nodes(i)%left=kernel%nodes(i)%left+n
      if(kernel%nodes(i)%right>0) kernel%nodes(i)%right=kernel%nodes(i)%right+n
    end do
  end function
  function kernel_sum(a,b) result(kernel)
    type(gp_kernel), intent(in) :: a,b
    type(gp_kernel) :: kernel
    kernel=combine(a,b,8)
  end function
  function kernel_product(a,b) result(kernel)
    type(gp_kernel), intent(in) :: a,b
    type(gp_kernel) :: kernel
    kernel=combine(a,b,9)
  end function
  function kernel_sum_scalar(a,b) result(kernel)
    type(gp_kernel), intent(in) :: a
    real(dp), intent(in) :: b
    type(gp_kernel) :: kernel
    kernel=combine(a,constant_covariance(b),8)
  end function
  function scalar_sum_kernel(a,b) result(kernel)
    real(dp), intent(in) :: a
    type(gp_kernel), intent(in) :: b
    type(gp_kernel) :: kernel
    kernel=combine(constant_covariance(a),b,8)
  end function
  function kernel_product_scalar(a,b) result(kernel)
    type(gp_kernel), intent(in) :: a
    real(dp), intent(in) :: b
    type(gp_kernel) :: kernel
    kernel=combine(a,constant_covariance(b),9)
  end function
  function scalar_product_kernel(a,b) result(kernel)
    real(dp), intent(in) :: a
    type(gp_kernel), intent(in) :: b
    type(gp_kernel) :: kernel
    kernel=combine(constant_covariance(a),b,9)
  end function
  function kernel_power_integer(a,exponent) result(kernel)
    type(gp_kernel), intent(in) :: a
    integer, intent(in) :: exponent
    type(gp_kernel) :: kernel
    kernel=kernel_power(a,real(exponent,dp))
  end function
  function kernel_power(a,exponent) result(kernel)
    type(gp_kernel), intent(in) :: a
    real(dp), intent(in) :: exponent
    type(gp_kernel) :: kernel
    type(kernel_node) :: root
    call require(a%is_set(),'GP kernel expression contains an empty child')
    call require(ieee_is_finite(exponent),'GP kernel exponent must be finite')
    root%kind=10;root%left=size(a%nodes);root%exponent=exponent
    kernel%nodes=[a%nodes,root]
    kernel%log_bounds=a%bounds()
  end function
  integer function leaf_dimensions(node) result(n)
    type(kernel_node), intent(in) :: node
    n=0
    select case(node%kind)
    case(1,2)
      if(.not.node%fixed(1)) n=size(node%lengths)
    case(3,4);n=count(.not.node%fixed)
    case(5:7,11);n=merge(0,1,node%fixed(1))
    end select
  end function
  integer function kernel_dimensions(self) result(n)
    class(gp_kernel), intent(in) :: self
    integer :: i
    call require(self%is_set(),'GP kernel is empty');n=0
    do i=1,size(self%nodes)
      n=n+leaf_dimensions(self%nodes(i))
    end do
  end function
  function parameter_values(node) result(values)
    type(kernel_node), intent(in) :: node
    real(dp), allocatable :: values(:)
    allocate(values(0))
    select case(node%kind)
    case(1,2)
      if(.not.node%fixed(1)) values=node%lengths
    case(3)
      if(.not.node%fixed(1)) values=[values,node%first]
      if(.not.node%fixed(2)) values=[values,node%lengths(1)]
    case(4)
      if(.not.node%fixed(1)) values=[values,node%lengths(1)]
      if(.not.node%fixed(2)) values=[values,node%first]
    case(5:7,11)
      if(.not.node%fixed(1)) values=[node%first]
    end select
  end function
  function kernel_theta(self) result(theta)
    class(gp_kernel), intent(in) :: self
    real(dp), allocatable :: theta(:),values(:)
    integer :: i,j
    call require(self%is_set(),'GP kernel is empty');allocate(theta(0))
    do i=1,size(self%nodes)
      values=parameter_values(self%nodes(i))
      do j=1,size(values)
        if(values(j)==0) then
          values(j)=ieee_value(0._dp,ieee_negative_inf)
        else
          values(j)=log(values(j))
        end if
      end do
      theta=[theta,values]
    end do
  end function
  function kernel_with_theta(self,theta) result(kernel)
    class(gp_kernel), intent(in) :: self
    real(dp), intent(in) :: theta(:)
    type(gp_kernel) :: kernel
    real(dp), allocatable :: values(:)
    integer :: i,j,n,pos
    call require(size(theta)==self%n_dims(),'GP kernel theta length mismatch')
    call require(.not.any(ieee_is_nan(theta)),'GP kernel theta must not contain NaN')
    call require(all(theta<=log(huge(1._dp))),'GP kernel theta exceeds exponential range')
    kernel%nodes=self%nodes
    if(allocated(self%log_bounds)) kernel%log_bounds=self%log_bounds
    pos=0
    do i=1,size(kernel%nodes)
      associate(node=>kernel%nodes(i))
        n=leaf_dimensions(node);values=exp(theta(pos+1:pos+n));j=0
        select case(node%kind)
        case(1,2)
          if(n>0) node%lengths=values
        case(3)
          if(.not.node%fixed(1)) then
            j=j+1;node%first=values(j)
          end if
          if(.not.node%fixed(2)) node%lengths(1)=values(j+1)
        case(4)
          if(.not.node%fixed(1)) then
            j=j+1;node%lengths(1)=values(j)
          end if
          if(.not.node%fixed(2)) node%first=values(j+1)
        case(5:7,11)
          if(n>0) node%first=values(1)
        end select
        pos=pos+n
      end associate
    end do
  end function
  function kernel_bounds(self) result(bounds)
    class(gp_kernel), intent(in) :: self
    real(dp), allocatable :: bounds(:,:)
    integer :: n
    n=self%n_dims();allocate(bounds(n,2))
    bounds(:,1)=log(1.e-5_dp);bounds(:,2)=log(1.e5_dp)
    if(allocated(self%log_bounds)) bounds=self%log_bounds
  end function
  function kernel_with_bounds(self,bounds) result(kernel)
    class(gp_kernel), intent(in) :: self
    real(dp), intent(in) :: bounds(:,:)
    type(gp_kernel) :: kernel
    call require(all(shape(bounds)==[self%n_dims(),2]),'GP kernel bound shape mismatch')
    call require(.not.any(ieee_is_nan(bounds)),'GP kernel bounds must not contain NaN')
    call require(all(bounds(:,1)<=bounds(:,2)),'GP kernel lower bounds exceed upper bounds')
    call require(all(bounds(:,1)<huge(1._dp)).and.all(bounds(:,2)>-huge(1._dp)), &
      'GP kernel bound endpoints have invalid infinity signs')
    kernel%nodes=self%nodes;kernel%log_bounds=bounds
  end function
  subroutine leaf_value(node,x,y,auto,i,j,value,gradient)
    type(kernel_node), intent(in) :: node
    real(dp), intent(in) :: x(:),y(:)
    logical, intent(in) :: auto
    integer, intent(in) :: i,j
    real(dp), intent(out) :: value,gradient(:)
    real(dp) :: d(size(x)),lengths(size(x)),r2,r,z,base,tmp,factor,arg,s,c,l,a,nu,logk
    real(dp) :: derivative(size(x))
    integer :: k
    gradient=0;derivative=0
    if(node%kind<=4) then
      call require(size(node%lengths)==1.or.size(node%lengths)==size(x),'GP kernel length count mismatch')
      call require(all(node%lengths>0),'GP kernel lengths must be positive')
      lengths=node%lengths(1)
      if(size(node%lengths)>1) lengths=node%lengths
      d=((x-y)/lengths)**2;r2=sum(d);r=sqrt(r2)
    end if
    select case(node%kind)
    case(1)
      value=exp(-.5_dp*r2);derivative=d*value
    case(2)
      nu=node%nu
      if(.not.ieee_is_finite(nu)) then
        value=exp(-.5_dp*r2);derivative=d*value
      else if(nu==.5_dp) then
        value=exp(-r)
        if(r>0) derivative=d*value/r
      else if(nu==1.5_dp) then
        z=sqrt(3._dp)*r;value=(1+z)*exp(-z);derivative=3*d*exp(-z)
      else if(nu==2.5_dp) then
        z=sqrt(5._dp)*r;value=(1+z+z*z/3)*exp(-z);derivative=(5._dp/3)*d*(1+z)*exp(-z)
      else
        z=sqrt(2*nu)*r
        if(r==0) z=sqrt(2*nu)*epsilon(1._dp)
        logk=log_besselk(nu,z)
        value=exp((1-nu)*log(2._dp)-log_gamma(nu)+nu*log(z)+logk)
        if(r>0.and.size(gradient)>0) then
          factor=z*exp(log_besselk(nu-1,z)-logk);derivative=value*factor*d/r2
        end if
      end if
      if(auto.and.i==j) then
        value=1;derivative=0
      end if
    case(3)
      l=node%lengths(1);a=node%first
      call check_positive(a,'alpha');base=1+r2/(2*a);value=base**(-a);k=0
      if(.not.node%fixed(1).and.size(gradient)>0) then
        k=k+1;gradient(k)=value*(-a*log(base)+r2/(2*base))
      end if
      if(.not.node%fixed(2).and.size(gradient)>0) gradient(k+1)=value*r2/base
    case(4)
      l=node%lengths(1);call check_positive(node%first,'periodicity')
      r=sqrt(sum((x-y)**2));arg=acos(-1._dp)*r/node%first;s=sin(arg);c=cos(arg)
      value=exp(-2*(s/l)**2);k=0
      if(.not.node%fixed(1).and.size(gradient)>0) then
        k=k+1;gradient(k)=4*(s/l)**2*value
      end if
      if(.not.node%fixed(2).and.size(gradient)>0) gradient(k+1)=4*arg*c*s/l**2*value
    case(5)
      value=dot_product(x,y)+node%first**2
      if(size(gradient)>0) gradient=2*node%first**2
    case(6)
      value=node%first
      if(size(gradient)>0) gradient=value
    case(7)
      value=0
      if(auto.and.i==j) value=node%first
      if(size(gradient)>0) gradient=value
    end select
    if(node%kind==1.or.node%kind==2) then
      if(size(gradient)>0) then
        if(size(node%lengths)==1) then
          gradient(1)=sum(derivative)
        else
          gradient=derivative
        end if
      end if
    end if
  end subroutine
  recursive function evaluate(self,node,x,y,auto,want_gradient) result(out)
    class(gp_kernel), intent(in) :: self
    integer, intent(in) :: node
    real(dp), intent(in) :: x(:,:),y(:,:)
    logical, intent(in) :: auto,want_gradient
    type(evaluation) :: out,left,right
    integer :: i,j,n,m,a,b,dims
    real(dp) :: exponent,theta,base_gamma,shift_gamma
    real(dp),allocatable::base(:,:),shift(:,:)
    n=size(x,1);m=size(y,1)
    associate(current=>self%nodes(node))
      if(current%kind==11)then
        if(auto)then
          out%value=pairwise_values(current,x,gamma=current%first)
        else
          out%value=pairwise_values(current,x,y,current%first)
        endif
        dims=0;if(want_gradient)dims=leaf_dimensions(current)
        allocate(out%gradient(n,m,dims))
        if(dims>0)then
          base_gamma=0;shift_gamma=0
          if(current%first>0)then
            theta=log(current%first);base_gamma=exp(theta);shift_gamma=exp(theta+1.e-10_dp)
          endif
          if(auto)then
            base=pairwise_values(current,x,gamma=base_gamma);shift=pairwise_values(current,x,gamma=shift_gamma)
          else
            base=pairwise_values(current,x,y,base_gamma);shift=pairwise_values(current,x,y,shift_gamma)
          endif
          out%gradient(:,:,1)=(shift-base)/1.e-10_dp
        endif
        return
      endif
      if(current%kind<=7) then
        if(current%kind<=5)call require(size(x,2)==size(y,2),'GP kernel feature count mismatch')
        dims=0;if(want_gradient) dims=leaf_dimensions(current)
        allocate(out%value(n,m),out%gradient(n,m,dims))
        do j=1,m
          do i=1,n
            call leaf_value(current,x(i,:),y(j,:),auto,i,j,out%value(i,j),out%gradient(i,j,:))
          end do
        end do
        return
      end if
      left=evaluate(self,current%left,x,y,auto,want_gradient);a=size(left%gradient,3)
      if(current%kind==10) then
        exponent=current%exponent
        call require(.not.any(left%value<0).or.exponent==anint(exponent),'GP kernel fractional power of negative value')
        call require(.not.any(left%value==0).or.exponent>=0,'GP kernel negative power of zero value')
        out%value=left%value**exponent;allocate(out%gradient(n,m,a));out%gradient=0
        if(exponent/=0) then
          do j=1,m
            do i=1,n
              if(left%value(i,j)/=0) out%gradient(i,j,:)= &
                exponent*left%value(i,j)**(exponent-1)*left%gradient(i,j,:)
            end do
          end do
        end if
        return
      end if
      right=evaluate(self,current%right,x,y,auto,want_gradient);b=size(right%gradient,3)
      allocate(out%gradient(n,m,a+b))
      if(current%kind==8) then
        out%value=left%value+right%value;out%gradient(:,:,:a)=left%gradient;out%gradient(:,:,a+1:)=right%gradient
      else
        out%value=left%value*right%value
        do i=1,a
          out%gradient(:,:,i)=left%gradient(:,:,i)*right%value
        end do
        do i=1,b
          out%gradient(:,:,a+i)=right%gradient(:,:,i)*left%value
        end do
      end if
    end associate
  end function
  function kernel_matrix(self,x,y) result(matrix)
    class(gp_kernel), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: y(:,:)
    real(dp), allocatable :: matrix(:,:)
    type(evaluation) :: out
    call require(self%is_set(),'GP kernel is empty');call check_x(x)
    if(present(y)) then
      call check_x(y)
      out=evaluate(self,size(self%nodes),x,y,.false.,.false.)
    else
      out=evaluate(self,size(self%nodes),x,x,.true.,.false.)
    end if
    matrix=out%value
  end function
  function kernel_gradient(self,x) result(gradient)
    class(gp_kernel), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: gradient(:,:,:)
    type(evaluation) :: out
    call require(self%is_set(),'GP kernel is empty');call check_x(x)
    out=evaluate(self,size(self%nodes),x,x,.true.,.true.);gradient=out%gradient
  end function
  function kernel_diag(self,x) result(diagonal)
    class(gp_kernel), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: diagonal(:),values(:,:),row(:,:)
    integer :: k,i,n
    call require(self%is_set(),'GP kernel is empty');call check_x(x)
    n=size(x,1);allocate(values(n,size(self%nodes)))
    do k=1,size(self%nodes)
      associate(node=>self%nodes(k))
        select case(node%kind)
        case(1:4);values(:,k)=1
        case(5);values(:,k)=sum(x*x,dim=2)+node%first**2
        case(6,7);values(:,k)=node%first
        case(11)
          do i=1,n
            row=pairwise_values(node,x(i:i,:),gamma=node%first)
            call require(all(shape(row)==[1,1]),'GP pairwise diagonal requires scalar row kernels')
            values(i,k)=row(1,1)
          enddo
        case(8);values(:,k)=values(:,node%left)+values(:,node%right)
        case(9);values(:,k)=values(:,node%left)*values(:,node%right)
        case(10)
          call require(.not.any(values(:,node%left)<0).or.node%exponent==anint(node%exponent), &
            'GP kernel fractional power of negative value')
          call require(.not.any(values(:,node%left)==0).or.node%exponent>=0,'GP kernel negative power of zero value')
          values(:,k)=values(:,node%left)**node%exponent
        end select
        if(node%kind<=4) then
          call require(size(node%lengths)==1.or.size(node%lengths)==size(x,2),'GP kernel length count mismatch')
          call require(all(node%lengths>0),'GP kernel lengths must be positive')
        end if
        if(node%kind==3) call check_positive(node%first,'alpha')
        if(node%kind==4) call check_positive(node%first,'periodicity')
      end associate
    end do
    diagonal=values(:,size(self%nodes))
  end function
end module
