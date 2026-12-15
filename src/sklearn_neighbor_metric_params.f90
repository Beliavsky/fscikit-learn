! Named metric parameters follow sklearn 1.6.1 neighbors/_base.py (BSD).
! Owned typed parameter storage/factory adapters are original MIT contributions.
module sklearn_neighbor_metric_params
 use sklearn_common,only:dp,require
 use sklearn_distance_metrics,only:distance_metric,get_metric
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite
 implicit none
 private
 abstract interface
  function metric_callback(x,y)result(value)
   import dp
   real(dp),intent(in)::x(:),y(:)
   real(dp)::value
  end function
 end interface
 public::neighbor_metric_parameters
 type::neighbor_metric_parameters
  real(dp),allocatable::p,w(:),v(:),covariance(:,:),vi(:,:)
  procedure(metric_callback),pointer,nopass::func=>null()
 contains
  procedure::configured
  procedure::resolve
  procedure::kernel
 end type
contains
 logical function configured(self)result(value)
  class(neighbor_metric_parameters),intent(in)::self
  value=allocated(self%p).or.allocated(self%w).or.allocated(self%v).or. &
   allocated(self%covariance).or.allocated(self%vi).or.associated(self%func)
 end function
 subroutine resolve(self,metric,constructor_p,name,p,parameters)
  class(neighbor_metric_parameters),intent(in)::self
  character(*),intent(in)::metric
  real(dp),intent(in)::constructor_p
  character(*),intent(out)::name
  real(dp),intent(out)::p
  type(neighbor_metric_parameters),intent(out)::parameters
  parameters=self;name=metric;p=constructor_p
  if(metric=='p')then
   p=2;if(allocated(self%p))p=self%p
  end if
  if(metric/='minkowski')return
  if(allocated(self%p))p=self%p
  parameters%p=p
  if(allocated(self%w))return
  if(ieee_is_nan(p))return
  if(p==1)name='manhattan'
  if(p==2)name='euclidean'
  if(.not.ieee_is_finite(p).and..not.ieee_is_nan(p).and.p>0)name='chebyshev'
  if(name/=metric)deallocate(parameters%p)
 end subroutine
 function kernel(self,metric,constructor_p)result(value)
  class(neighbor_metric_parameters),intent(in)::self
  character(*),intent(in)::metric
  real(dp),intent(in)::constructor_p
  type(distance_metric)::value
  real(dp)::power
  call require(.not.(allocated(self%v).and.allocated(self%covariance)), &
   'provide one vector or matrix representation of metric V')
  if(associated(self%func))then
   if(allocated(self%covariance))then
    value=get_metric(metric,p=self%p,w=self%w,v=self%covariance,vi=self%vi,func=self%func)
   else
    value=get_metric(metric,p=self%p,w=self%w,v=self%v,vi=self%vi,func=self%func)
   end if
   return
  end if
  if(metric=='minkowski')then
   power=constructor_p;if(allocated(self%p))power=self%p
   if(.not.ieee_is_nan(power))call require(power>0,'Minkowski p must be greater than zero')
   if(allocated(self%covariance))then
    value=get_metric(metric,p=power,w=self%w,v=self%covariance,vi=self%vi)
   else
    value=get_metric(metric,p=power,w=self%w,v=self%v,vi=self%vi)
   end if
  else
   if(allocated(self%covariance))then
    value=get_metric(metric,p=self%p,w=self%w,v=self%covariance,vi=self%vi)
   else
    value=get_metric(metric,p=self%p,w=self%w,v=self%v,vi=self%vi)
   end if
  end if
 end function
end module
