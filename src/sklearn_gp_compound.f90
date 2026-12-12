! CompoundKernel contracts: sklearn 1.6.1 gaussian_process/kernels.py (BSD-3-Clause).
! Owned typed collection and Fortran interfaces are original MIT contributions.
module sklearn_gp_compound
  use sklearn_common,only:dp,require
  use sklearn_gp_kernels,only:gp_kernel
  implicit none
  private
  public::compound_kernel,compound_covariance
  type::compound_kernel
    private
    type(gp_kernel),allocatable::kernels(:)
  contains
    procedure::matrix=>compound_matrix
    procedure::diag=>compound_diag
    procedure::gradient=>compound_gradient
    procedure::theta=>compound_theta
    procedure::bounds=>compound_bounds
    procedure::n_dims=>compound_dimensions
    procedure::is_stationary=>compound_stationary
    procedure::requires_vector_input=>compound_vector_input
    procedure::children=>compound_children
  end type
contains
  function compound_covariance(kernels)result(collection)
    type(gp_kernel),intent(in)::kernels(:)
    type(compound_kernel)::collection
    integer::i
    do i=1,size(kernels)
      call require(kernels(i)%is_set(),'CompoundKernel child is empty')
    enddo
    collection%kernels=kernels
  end function
  integer function child_count(self)result(n)
    class(compound_kernel),intent(in)::self
    call require(allocated(self%kernels),'CompoundKernel collection is unallocated')
    n=size(self%kernels)
  end function
  function compound_children(self)result(kernels)
    class(compound_kernel),intent(in)::self
    type(gp_kernel),allocatable::kernels(:)
    integer::n
    n=child_count(self);kernels=self%kernels
  end function
  function compound_matrix(self,x,y)result(values)
    class(compound_kernel),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::y(:,:)
    real(dp),allocatable::values(:,:,:)
    integer::i,n,m
    n=child_count(self);call require(n>0,'CompoundKernel requires at least one child')
    m=size(x,1);if(present(y))m=size(y,1)
    allocate(values(size(x,1),m,n))
    do i=1,n
      values(:,:,i)=self%kernels(i)%matrix(x,y)
    enddo
  end function
  function compound_diag(self,x)result(values)
    class(compound_kernel),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:)
    integer::i,n
    n=child_count(self);call require(n>0,'CompoundKernel requires at least one child')
    allocate(values(size(x,1),n))
    do i=1,n
      values(:,i)=self%kernels(i)%diag(x)
    enddo
  end function
  function compound_gradient(self,x)result(values)
    class(compound_kernel),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::values(:,:,:,:)
    integer::i,n,d
    n=child_count(self);call require(n>0,'CompoundKernel requires at least one child')
    d=self%kernels(1)%n_dims()
    do i=2,n
      call require(self%kernels(i)%n_dims()==d,'CompoundKernel gradient requires equal child dimensions')
    enddo
    allocate(values(size(x,1),size(x,1),d,n))
    do i=1,n
      values(:,:,:,i)=self%kernels(i)%gradient(x)
    enddo
  end function
  function compound_theta(self)result(values)
    class(compound_kernel),intent(in)::self
    real(dp),allocatable::values(:),part(:)
    integer::i,n,d,offset
    n=child_count(self);call require(n>0,'CompoundKernel requires at least one child')
    d=self%n_dims();allocate(values(d));offset=0
    do i=1,n
      part=self%kernels(i)%theta();values(offset+1:offset+size(part))=part;offset=offset+size(part)
    enddo
  end function
  function compound_bounds(self)result(values)
    class(compound_kernel),intent(in)::self
    real(dp),allocatable::values(:,:),part(:,:)
    integer::i,n,d,offset
    n=child_count(self);call require(n>0,'CompoundKernel requires at least one child')
    d=self%n_dims()
    if(d==0)then
      allocate(values(n,0));return
    endif
    allocate(values(d,2));offset=0
    do i=1,n
      call require(self%kernels(i)%n_dims()>0,'CompoundKernel bounds cannot stack fixed and active children')
      part=self%kernels(i)%bounds();values(offset+1:offset+size(part,1),:)=part;offset=offset+size(part,1)
    enddo
  end function
  integer function compound_dimensions(self)result(d)
    class(compound_kernel),intent(in)::self
    integer::i,n
    n=child_count(self);call require(n>0,'CompoundKernel requires at least one child');d=0
    do i=1,n
      d=d+self%kernels(i)%n_dims()
    enddo
  end function
  logical function compound_stationary(self)result(stationary)
    class(compound_kernel),intent(in)::self
    integer::i,n
    n=child_count(self);stationary=.true.
    do i=1,n
      stationary=stationary.and.self%kernels(i)%is_stationary()
    enddo
  end function
  logical function compound_vector_input(self)result(required)
    class(compound_kernel),intent(in)::self
    integer::i,n
    n=child_count(self);required=.false.
    do i=1,n
      required=required.or.self%kernels(i)%requires_vector_input()
    enddo
  end function
end module
