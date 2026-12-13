! sklearn 1.6.1 metrics/pairwise.py public RBF/poly/sigmoid kernels (BSD).
! Shared products/norms retain their sklearn/SciPy/NumPy/OpenBLAS notices.
! Typed parameter broadcasting and IEEE-state adapters are original MIT work.
module sklearn_public_kernels
  use sklearn_numpy_tanh,only:numpy_tanh
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_kernel_dispatch,only:pairwise_kernels
  use sklearn_euclidean,only:euclidean_distances
  use,intrinsic::iso_fortran_env,only:real32,int8,int16,int64
  use,intrinsic::iso_c_binding,only:c_double
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::rbf_kernel,polynomial_kernel,sigmoid_kernel
  type::input_view
    real(dp),pointer::dense(:,:)=>null()
    type(csr_matrix),pointer::sparse=>null()
    integer::n=0,p=0
  end type
  interface view
    module procedure dense_view,sparse_view
  end interface
  interface
    function c_pow(x,y)bind(C,name='pow')result(value)
      import c_double
      real(c_double),value::x,y
      real(c_double)::value
    end function
  end interface
  interface rbf_kernel
    module procedure rbf_kernel_dd,rbf_kernel_ss,rbf_kernel_sd,rbf_kernel_ds
  end interface
  interface polynomial_kernel
    module procedure polynomial_kernel_dd,polynomial_kernel_ss,polynomial_kernel_sd,polynomial_kernel_ds
  end interface
  interface sigmoid_kernel
    module procedure sigmoid_kernel_dd,sigmoid_kernel_ss,sigmoid_kernel_sd,sigmoid_kernel_ds
  end interface
contains
  function dense_view(x)result(v)
    real(dp),target,intent(in)::x(:,:)
    type(input_view)::v
    v%dense=>x;v%n=size(x,1);v%p=size(x,2)
  end function
  impure elemental real(dp) function negative_gamma(x)result(value)
    class(*),intent(in)::x
    ! RBF negates the ndarray before float64 multiplication. Preserve NumPy
    ! signed-integer minimum wrap and its rejection of boolean negation.
    select type(x)
    type is(real(dp));value=-x
    type is(real(real32));value=real(-x,dp)
    type is(integer)
      value=real(x,dp);if(x/=-huge(x)-1)value=real(-x,dp)
    type is(integer(int64))
      value=real(x,dp);if(x/=-huge(x)-1)value=real(-x,dp)
    type is(integer(int16))
      value=real(x,dp);if(x/=-huge(x)-1)value=real(-x,dp)
    type is(integer(int8))
      value=real(x,dp);if(x/=-huge(x)-1)value=real(-x,dp)
    class default
      value=0;call require(.false.,'RBF gamma arrays require real or signed integer values')
    end select
  end function
  function sparse_view(x)result(v)
    type(csr_matrix),target,intent(in)::x
    type(input_view)::v
    v%sparse=>x;v%n=x%n_rows;v%p=x%n_cols
  end function
  impure elemental real(dp) function numeric_value(x)result(value)
    class(*),intent(in)::x
    select type(x)
    type is(real(dp));value=x
    type is(real(real32));value=real(x,dp)
    type is(integer);value=real(x,dp)
    type is(integer(int64));value=real(x,dp)
    type is(integer(int16));value=real(x,dp)
    type is(integer(int8));value=real(x,dp)
    type is(logical);value=real(merge(1,0,x),dp)
    class default
      value=0;call require(.false.,'kernel parameters must be real numeric values')
    end select
  end function
  real(dp) function scalar_parameter(x,default,label,minimum)result(value)
    class(*),optional,intent(in)::x(..)
    real(dp),intent(in)::default
    character(*),intent(in)::label
    real(dp),optional,intent(in)::minimum
    value=default
    if(present(x))then
      select rank(x)
      rank(0);value=numeric_value(x)
      rank default
        call require(.false.,label//' must be a scalar')
      end select
    end if
    call require(ieee_is_finite(value),label//' must be finite')
    if(present(minimum))call require(value>=minimum,label//' is below its minimum')
  end function
  function gamma_values(x,n,m,features,negative)result(values)
    class(*),optional,intent(in)::x(..)
    integer,intent(in)::n,m,features
    logical,intent(in)::negative
    real(dp),allocatable::values(:,:)
    if(.not.present(x))then
      allocate(values(1,1));values=1._dp/features
      if(negative)values=-values
      return
    end if
    select rank(x)
    rank(0)
      allocate(values(1,1));values(1,1)=numeric_value(x)
      call require(ieee_is_finite(values(1,1)),'scalar kernel gamma must be finite')
      call require(values(1,1)>=0,'scalar kernel gamma must be nonnegative')
      if(negative)values=-values
    rank(1)
      call require(size(x)==1.or.size(x)==m,'kernel gamma vector cannot broadcast into the result')
      allocate(values(1,size(x)))
      if(negative)then
        values(1,:)=negative_gamma(x)
      else
        values(1,:)=numeric_value(x)
      end if
    rank(2)
      call require((size(x,1)==1.or.size(x,1)==n).and.(size(x,2)==1.or.size(x,2)==m), &
        'kernel gamma matrix cannot broadcast into the result')
      if(negative)then
        values=negative_gamma(x)
      else
        values=numeric_value(x)
      end if
    rank default
      call require(.false.,'kernel gamma arrays must have rank one or two')
    end select
    ! Source's Hidden(ndarray) legacy route deliberately bypasses scalar
    ! finite/nonnegative constraints. Shape/dtype rules still apply.
  end function
  function evaluate(a,b,kind,gamma,degree,coef0)result(values)
    type(input_view),intent(in)::a,b
    integer,intent(in)::kind
    class(*),optional,intent(in)::gamma(..),degree(..),coef0(..)
    real(dp),allocatable::values(:,:),g(:,:)
    real(dp)::power,offset,scale
    logical::modes(size(ieee_all)),flags(size(ieee_all))
    integer::i,j
    call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
    power=3;offset=1
    if(kind==2)power=scalar_parameter(degree,3._dp,'polynomial degree',1._dp)
    if(kind/=1)offset=scalar_parameter(coef0,1._dp,'kernel coef0')
    call require(a%n>0.and.b%n>0.and.a%p>0.and.b%p>0,'kernel inputs require samples and features')
    call require(a%p==b%p,'kernel feature counts differ')
    g=gamma_values(gamma,a%n,b%n,a%p,kind==1)
    if(associated(a%dense).and.associated(b%dense))then
      if(kind==1)then
        values=euclidean_distances(a%dense,b%dense,squared=.true.)
      else
        values=pairwise_kernels(a%dense,b%dense,metric='linear')
      end if
    else if(associated(a%sparse).and.associated(b%sparse))then
      if(kind==1)then
        values=euclidean_distances(a%sparse,b%sparse,squared=.true.)
      else
        values=pairwise_kernels(a%sparse,b%sparse,metric='linear')
      end if
    else if(associated(a%sparse))then
      if(kind==1)then
        values=euclidean_distances(a%sparse,b%dense,squared=.true.)
      else
        values=pairwise_kernels(a%sparse,b%dense,metric='linear')
      end if
    else
      if(kind==1)then
        values=euclidean_distances(a%dense,b%sparse,squared=.true.)
      else
        values=pairwise_kernels(a%dense,b%sparse,metric='linear')
      end if
    end if
    do j=1,b%n
      do i=1,a%n
        scale=g(min(i,size(g,1)),min(j,size(g,2)))
        select case(kind)
        case(1);values(i,j)=exp(scale*values(i,j))
        case(2);values(i,j)=c_pow(scale*values(i,j)+offset,power)
        case(3);values(i,j)=numpy_tanh(scale*values(i,j)+offset)
        end select
      end do
    end do
    call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
  end function
  function rbf_kernel_dd(x,y,gamma)result(values)
    real(dp),target,intent(in)::x(:,:)
    real(dp),target,optional,intent(in)::y(:,:)
    class(*),optional,intent(in)::gamma(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    if(present(y))b=view(y)
    values=evaluate(a,b,1,gamma=gamma)
  end function
  function rbf_kernel_ss(x,y,gamma)result(values)
    type(csr_matrix),target,intent(in)::x
    type(csr_matrix),target,optional,intent(in)::y
    class(*),optional,intent(in)::gamma(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    if(present(y))b=view(y)
    values=evaluate(a,b,1,gamma=gamma)
  end function
  function rbf_kernel_sd(x,y,gamma)result(values)
    type(csr_matrix),target,intent(in)::x
    real(dp),target,intent(in)::y(:,:)
    class(*),optional,intent(in)::gamma(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    b=view(y)
    values=evaluate(a,b,1,gamma=gamma)
  end function
  function rbf_kernel_ds(x,y,gamma)result(values)
    real(dp),target,intent(in)::x(:,:)
    type(csr_matrix),target,intent(in)::y
    class(*),optional,intent(in)::gamma(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    b=view(y)
    values=evaluate(a,b,1,gamma=gamma)
  end function
  function polynomial_kernel_dd(x,y,degree,gamma,coef0)result(values)
    real(dp),target,intent(in)::x(:,:)
    real(dp),target,optional,intent(in)::y(:,:)
    class(*),optional,intent(in)::degree(..),gamma(..),coef0(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    if(present(y))b=view(y)
    values=evaluate(a,b,2,degree=degree,gamma=gamma,coef0=coef0)
  end function
  function polynomial_kernel_ss(x,y,degree,gamma,coef0)result(values)
    type(csr_matrix),target,intent(in)::x
    type(csr_matrix),target,optional,intent(in)::y
    class(*),optional,intent(in)::degree(..),gamma(..),coef0(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    if(present(y))b=view(y)
    values=evaluate(a,b,2,degree=degree,gamma=gamma,coef0=coef0)
  end function
  function polynomial_kernel_sd(x,y,degree,gamma,coef0)result(values)
    type(csr_matrix),target,intent(in)::x
    real(dp),target,intent(in)::y(:,:)
    class(*),optional,intent(in)::degree(..),gamma(..),coef0(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    b=view(y)
    values=evaluate(a,b,2,degree=degree,gamma=gamma,coef0=coef0)
  end function
  function polynomial_kernel_ds(x,y,degree,gamma,coef0)result(values)
    real(dp),target,intent(in)::x(:,:)
    type(csr_matrix),target,intent(in)::y
    class(*),optional,intent(in)::degree(..),gamma(..),coef0(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    b=view(y)
    values=evaluate(a,b,2,degree=degree,gamma=gamma,coef0=coef0)
  end function
  function sigmoid_kernel_dd(x,y,gamma,coef0)result(values)
    real(dp),target,intent(in)::x(:,:)
    real(dp),target,optional,intent(in)::y(:,:)
    class(*),optional,intent(in)::gamma(..),coef0(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    if(present(y))b=view(y)
    values=evaluate(a,b,3,gamma=gamma,coef0=coef0)
  end function
  function sigmoid_kernel_ss(x,y,gamma,coef0)result(values)
    type(csr_matrix),target,intent(in)::x
    type(csr_matrix),target,optional,intent(in)::y
    class(*),optional,intent(in)::gamma(..),coef0(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    if(present(y))b=view(y)
    values=evaluate(a,b,3,gamma=gamma,coef0=coef0)
  end function
  function sigmoid_kernel_sd(x,y,gamma,coef0)result(values)
    type(csr_matrix),target,intent(in)::x
    real(dp),target,intent(in)::y(:,:)
    class(*),optional,intent(in)::gamma(..),coef0(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    b=view(y)
    values=evaluate(a,b,3,gamma=gamma,coef0=coef0)
  end function
  function sigmoid_kernel_ds(x,y,gamma,coef0)result(values)
    real(dp),target,intent(in)::x(:,:)
    type(csr_matrix),target,intent(in)::y
    class(*),optional,intent(in)::gamma(..),coef0(..)
    real(dp),allocatable::values(:,:)
    type(input_view)::a,b
    a=view(x);b=a
    b=view(y)
    values=evaluate(a,b,3,gamma=gamma,coef0=coef0)
  end function
end module
