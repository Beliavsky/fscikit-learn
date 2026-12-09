! scipy 1.15.3 special._logsumexp real, unweighted reduction for mixtures.
! Source BSD conditions retained in THIRD_PARTY_NOTICES; native adapter MIT.
module sklearn_mixture_logprob
  use sklearn_common,only:dp
  use,intrinsic::iso_c_binding,only:c_double
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::mixture_logsumexp,mixture_numpy_sum,mixture_entropy
  interface
    function mixture_c_log1p(x)bind(C,name='log1p')result(value)
      import c_double
      real(c_double),value::x
      real(c_double)::value
    end function
  end interface
contains
  recursive real(dp)function mixture_numpy_sum(a)result(value)
    real(dp),intent(in)::a(:)
    real(dp)::lane(8)
    integer::n,i,whole,half
    n=size(a);value=-0._dp
    if(n<8)then
      do i=1,n
        value=value+a(i)
      enddo
    else if(n<=128)then
      lane=a(:8);whole=n-mod(n,8)
      do i=9,whole,8
        lane=lane+a(i:i+7)
      enddo
      value=((lane(1)+lane(2))+(lane(3)+lane(4)))+((lane(5)+lane(6))+(lane(7)+lane(8)))
      do i=whole+1,n
        value=value+a(i)
      enddo
    else
      half=n/2;half=half-mod(half,8);value=mixture_numpy_sum(a(:half))+mixture_numpy_sum(a(half+1:))
    endif
  end function
  real(dp)function mixture_logsumexp(x)result(value)
    real(dp),intent(in)::x(:)
    real(dp)::maximum,mass,total,terms(size(x))
    integer::i
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    if(size(x)==0)then
      value=ieee_value(0._dp,ieee_negative_inf)
    else if(any(ieee_is_nan(x)))then
      value=ieee_value(0._dp,ieee_quiet_nan)
    else
      maximum=maxval(x)
      if(.not.ieee_is_finite(maximum))then
        value=maximum
      else
        mass=real(count(x==maximum),dp);terms=0
        do i=1,size(x)
          if(x(i)/=maximum)terms(i)=exp(x(i)-maximum)
        enddo
        total=mixture_numpy_sum(terms)
        if(total/=0)total=total/mass
        value=(mixture_c_log1p(total)+log(mass))+maximum
      endif
    endif
    call ieee_set_status(status)
  end function
  real(dp)function mixture_entropy(log_resp)result(value)
    real(dp),intent(in)::log_resp(:,:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    value=-0._dp
    if(size(log_resp)>0)value=-entropy_sum(log_resp,0,size(log_resp))
    call ieee_set_status(status)
  end function
  recursive real(dp)function entropy_sum(a,first,n)result(value)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::first,n
    real(dp)::lane(8)
    integer::i,whole,half
    value=-0._dp
    if(n<8)then
      do i=1,n
        value=value+entropy_term(a,first+i)
      enddo
    else if(n<=128)then
      do i=1,8
        lane(i)=entropy_term(a,first+i)
      enddo
      whole=n-mod(n,8)
      do i=9,whole
        lane(mod(i-1,8)+1)=lane(mod(i-1,8)+1)+entropy_term(a,first+i)
      enddo
      value=((lane(1)+lane(2))+(lane(3)+lane(4)))+((lane(5)+lane(6))+(lane(7)+lane(8)))
      do i=whole+1,n
        value=value+entropy_term(a,first+i)
      enddo
    else
      half=n/2;half=half-mod(half,8)
      value=entropy_sum(a,first,half)+entropy_sum(a,first+half,n-half)
    endif
  end function
  real(dp)function entropy_term(a,index)result(value)
    real(dp),intent(in)::a(:,:)
    integer,intent(in)::index
    real(dp)::entry
    entry=a((index-1)/size(a,2)+1,mod(index-1,size(a,2))+1)
    value=-0._dp
    if(entry/=ieee_value(0._dp,ieee_negative_inf))value=exp(entry)*entry
  end function
end module
