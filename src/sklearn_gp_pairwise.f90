! PairwiseKernel contracts from sklearn 1.6.1 gaussian_process/kernels.py (BSD).
! Typed construction bridge and borrowed row callback adapters are MIT.
module sklearn_gp_pairwise
  use sklearn_common,only:dp
  use sklearn_gp_kernels,only:gp_kernel,gp_pairwise_row,make_pairwise_covariance
  use sklearn_kernel_dispatch,only:pairwise_kernels
  implicit none
  private
  public::pairwise_covariance
  interface pairwise_covariance
    module procedure named_covariance,callback_covariance
  end interface
contains
  function named_covariance(metric,gamma,fixed,degree,coef0)result(kernel)
    character(*),optional,intent(in)::metric
    real(dp),optional,intent(in)::gamma,degree,coef0
    logical,optional,intent(in)::fixed
    type(gp_kernel)::kernel
    character(:),allocatable::name
    real(dp)::g,d,c
    logical::freeze
    name='linear';g=1;d=3;c=1;freeze=.false.
    if(present(metric))name=metric
    if(present(gamma))g=gamma
    if(present(degree))d=degree
    if(present(coef0))c=coef0
    if(present(fixed))freeze=fixed
    kernel=make_pairwise_covariance(evaluate_pairwise,name,g,freeze,d,c)
  end function
  function callback_covariance(metric,gamma,fixed)result(kernel)
    procedure(gp_pairwise_row)::metric
    real(dp),optional,intent(in)::gamma
    logical,optional,intent(in)::fixed
    type(gp_kernel)::kernel
    real(dp)::g
    logical::freeze
    g=1;freeze=.false.
    if(present(gamma))g=gamma
    if(present(fixed))freeze=fixed
    kernel=make_pairwise_covariance(evaluate_pairwise,'callback',g,freeze,3._dp,1._dp,metric)
  end function
  function evaluate_pairwise(x,y,metric,gamma,degree,coef0,callback)result(values)
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::y(:,:)
    character(*),intent(in)::metric
    real(dp),intent(in)::gamma,degree,coef0
    procedure(gp_pairwise_row),optional::callback
    real(dp),allocatable::values(:,:)
    if(present(callback))then
      values=pairwise_kernels(x,y,metric=row_callback)
    else
      values=pairwise_kernels(x,y,metric=metric,gamma=gamma,degree=degree,coef0=coef0,filter_params=.true.)
    endif
  contains
    function row_callback(a,b)result(value)
      real(dp),intent(in)::a(:),b(:)
      real(dp)::value
      value=callback(a,b,gamma)
    end function
  end function
end module
