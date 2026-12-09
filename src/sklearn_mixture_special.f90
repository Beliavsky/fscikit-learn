! SciPy 1.15.3 xsf/cephes gamma.h, beta.h and rgamma.h positive-argument paths.
! Copyright 1984, 1987, 1989, 1992 Stephen L. Moshier; SciPy translation 2024.
! Retained BSD terms: LICENSES/scipy-cephes-gamma-BSD. Native adapter MIT.
module sklearn_mixture_special
  use sklearn_common,only:dp
  use,intrinsic::iso_c_binding,only:c_double
  use,intrinsic::ieee_arithmetic
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::mixture_gammaln,mixture_betaln
  interface
    function source_log(x)bind(C,name='fsklearn_emi_log')result(y)
      import c_double
      real(c_double),value::x
      real(c_double)::y
    end function
    function source_exp(x)bind(C,name='fsklearn_emi_exp')result(y)
      import c_double
      real(c_double),value::x
      real(c_double)::y
    end function
  end interface
  real(dp),parameter::gamma_p(7)=[ &
    1.60119522476751861407E-4_dp, 1.19135147006586384913E-3_dp, &
    1.04213797561761569935E-2_dp, 4.76367800457137231464E-2_dp, &
    2.07448227648435975150E-1_dp, 4.94214826801497100753E-1_dp, &
    9.99999999999999996796E-1_dp]
  real(dp),parameter::gamma_q(8)=[ &
    -2.31581873324120129819E-5_dp, 5.39605580493303397842E-4_dp, &
    -4.45641913851797240494E-3_dp, 1.18139785222060435552E-2_dp, &
    3.58236398605498653373E-2_dp, -2.34591795718243348568E-1_dp, &
    7.14304917030273074085E-2_dp, 1.00000000000000000320E0_dp]
  real(dp),parameter::gamma_stir(5)=[ &
    7.87311395793093628397E-4_dp, -2.29549961613378126380E-4_dp, &
    -2.68132617805781232825E-3_dp, 3.47222221605458667310E-3_dp, &
    8.33333333333482257126E-2_dp]
  real(dp),parameter::gamma_a(5)=[ &
    8.11614167470508450300E-4_dp, -5.95061904284301438324E-4_dp, &
    7.93650340457716943945E-4_dp, -2.77777777730099687205E-3_dp, &
    8.33333333333331927722E-2_dp]
  real(dp),parameter::gamma_b(6)=[ &
    -1.37825152569120859100E3_dp, -3.88016315134637840924E4_dp, &
    -3.31612992738871184744E5_dp, -1.16237097492762307383E6_dp, &
    -1.72173700820839662146E6_dp, -8.53555664245765465627E5_dp]
  real(dp),parameter::gamma_c(6)=[ &
    -3.51815701436523470549E2_dp, -1.70642106651881159223E4_dp, &
    -2.20528590553854454839E5_dp, -1.13933444367982507207E6_dp, &
    -2.53252307177582951285E6_dp, -2.01889141433532773231E6_dp]
  real(dp),parameter::rgamma_r(16)=[ &
    3.13173458231230000000E-17_dp, -6.70718606477908000000E-16_dp, &
    2.20039078172259550000E-15_dp, 2.47691630348254132600E-13_dp, &
    -6.60074100411295197440E-12_dp, 5.13850186324226978840E-11_dp, &
    1.08965386454418662084E-9_dp, -3.33964630686836942556E-8_dp, &
    2.68975996440595483619E-7_dp, 2.96001177518801696639E-6_dp, &
    -8.04814124978471142852E-5_dp, 4.16609138709688864714E-4_dp, &
    5.06579864028608725080E-3_dp, -6.41925436109158228810E-2_dp, &
    -4.98558728684003594785E-3_dp, 1.27546015610523951063E-1_dp]
contains
  real(dp)function poly(x,c)result(y)
    real(dp),intent(in)::x,c(:)
    integer::i
    y=c(1)
    do i=2,size(c)
      y=y*x+c(i)
    enddo
  end function
  real(dp)function poly1(x,c)result(y)
    real(dp),intent(in)::x,c(:)
    integer::i
    y=x+c(1)
    do i=2,size(c)
      y=y*x+c(i)
    enddo
  end function
  impure elemental real(dp)function mixture_gammaln(x)result(y)
    real(dp),intent(in)::x
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    y=positive_lgam(x)
    call ieee_set_status(status)
  end function
  real(dp)function positive_lgam(x)result(y)
    real(dp),intent(in)::x
    real(dp)::z,p,u,w,q
    if(ieee_is_nan(x).or.x<0)then
      y=ieee_value(0._dp,ieee_quiet_nan);return
    endif
    if(.not.ieee_is_finite(x).or.x==0.or.x>2.556348e305_dp)then
      y=ieee_value(0._dp,ieee_positive_inf);return
    endif
    if(x<13)then
      z=1;p=0;u=x
      do while(u>=3)
        p=p-1;u=x+p;z=z*u
      enddo
      do while(u<2)
        z=z/u;p=p+1;u=x+p
      enddo
      if(u==2)then
        y=source_log(z);return
      endif
      p=p-2;w=x+p;p=w*poly(w,gamma_b)/poly1(w,gamma_c)
      y=source_log(z)+p;return
    endif
    q=((x-.5_dp)*source_log(x)-x)+.91893853320467274178_dp
    if(x>=1000)then
      if(x>1.e8_dp)then
        y=q;return
      endif
      p=1/(x*x)
      p=((7.9365079365079365079365e-4_dp*p-2.7777777777777777777778e-3_dp)*p+.0833333333333333333333_dp)/x
      y=q+p
    else
      p=1/(x*x);y=q+poly(p,gamma_a)/x
    endif
  end function
  real(dp)function positive_gamma(input)result(y)
    real(dp),intent(in)::input
    real(dp)::x,z,p,q,w,v
    x=input
    if(x>=171.624376956302725_dp)then
      y=ieee_value(0._dp,ieee_positive_inf);return
    endif
    if(x>33)then
      w=1/x;w=1+w*poly(w,gamma_stir);y=source_exp(x)
      if(x>143.01608_dp)then
        v=x**(.5_dp*x-.25_dp);y=v*(v/y)
      else
        y=x**(x-.5_dp)/y
      endif
      y=(2.50662827463100050242_dp*y)*w;return
    endif
    z=1
    do while(x>=3)
      x=x-1;z=z*x
    enddo
    do while(x<2)
      if(x<1.e-9_dp)then
        y=z/((1+.5772156649015329_dp*x)*x);return
      endif
      z=z/x;x=x+1
    enddo
    if(x==2)then
      y=z;return
    endif
    x=x-2;p=poly(x,gamma_p);q=poly(x,gamma_q);y=(z*p)/q
  end function
  real(dp)function reciprocal_gamma(x)result(y)
    real(dp),intent(in)::x
    real(dp)::z,w,b0,b1,b2,t
    integer::i
    if(x>4)then
      y=1/positive_gamma(x);return
    endif
    z=1;w=x
    do while(w>1)
      w=w-1;z=z*w
    enddo
    if(w==1)then
      y=1/z;return
    endif
    t=4*w-2;b0=rgamma_r(1);b1=0;b2=0
    do i=2,size(rgamma_r)
      b2=b1;b1=b0;b0=(t*b1-b2)+rgamma_r(i)
    enddo
    y=(w*(1+.5_dp*(b0-b2)))/z
  end function
  impure elemental real(dp)function mixture_betaln(input_a,input_b)result(y)
    real(dp),intent(in)::input_a,input_b
    real(dp)::a,b,t,ga,gb,reciprocal
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    a=input_a;b=input_b
    if(ieee_is_nan(a).or.ieee_is_nan(b).or.a<=0.or.b<=0)then
      y=ieee_value(0._dp,ieee_quiet_nan)
    else
      if(a<b)then
        t=a;a=b;b=t
      endif
      if(a>1.e6_dp*b.and.a>1.e6_dp)then
        y=positive_lgam(b)-b*source_log(a)
        y=y+b*(1-b)/(2*a)
        y=y+(b*(1-b)*(1-2*b))/((12*a)*a)
        y=y+((-b*b)*(1-b)*(1-b))/(((12*a)*a)*a)
      else if(a+b>171.624376956302725_dp)then
        y=positive_lgam(a+b);y=positive_lgam(b)-y;y=positive_lgam(a)+y
      else
        reciprocal=reciprocal_gamma(a+b);ga=positive_gamma(a);gb=positive_gamma(b)
        if(abs(abs(ga*reciprocal)-1)>abs(abs(gb*reciprocal)-1))then
          y=gb*reciprocal;y=y*ga
        else
          y=ga*reciprocal;y=y*gb
        endif
        y=source_log(abs(y))
      endif
    endif
    call ieee_set_status(status)
  end function
end module
