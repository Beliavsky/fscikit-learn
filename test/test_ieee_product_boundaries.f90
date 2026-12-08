program test_ieee_product_boundaries
 use sklearn_common,only:dp,require
 use sklearn_ieee_math,only:ieee_product
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite,ieee_is_negative
 use,intrinsic::ieee_exceptions,only:ieee_set_flag,ieee_get_flag,ieee_invalid,ieee_divide_by_zero,ieee_overflow
 implicit none
 real(dp)::a,b,actual,expected
 integer::u,n,i,nans=0,infs=0,subnormal=0
 logical::flag
 character(512)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
  actual=ieee_product(huge(1._dp),1._dp);call require(actual==huge(1._dp),'largest finite product')
  actual=ieee_product(huge(1._dp),nearest(1._dp,1._dp));call require(.not.ieee_is_finite(actual),'last-ulp overflowing product')
  actual=ieee_product(0._dp,-2._dp);call require(actual==0.and.ieee_is_negative(actual),'product negative zero')
  print *,'IEEE product native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)n
 do i=1,n
  read(u,*)a,b,expected
  call ieee_set_flag(ieee_invalid,.false.);call ieee_set_flag(ieee_divide_by_zero,.false.);call ieee_set_flag(ieee_overflow,.false.)
  actual=ieee_product(a,b)
  if(ieee_is_nan(expected))then
   call require(ieee_is_nan(actual),'product NaN class');nans=nans+1
  else
   call require(.not.ieee_is_nan(actual),'product unexpected NaN')
   if(.not.ieee_is_finite(expected))then
    call require(.not.ieee_is_finite(actual),'product infinity class')
    call require(ieee_is_negative(actual).eqv.ieee_is_negative(expected),'product infinity sign');infs=infs+1
   else
    if(transfer(actual,0_int64)/=transfer(expected,0_int64))then
     print *,i,a,b,actual,expected,transfer(actual,0_int64),transfer(expected,0_int64)
     error stop 'product finite bit pattern mismatch'
    end if
    if(expected/=0)then
     if(abs(expected)<tiny(1._dp))subnormal=subnormal+1
    end if
   end if
  end if
  call ieee_get_flag(ieee_invalid,flag);call require(.not.flag,'product invalid flag clear')
  call ieee_get_flag(ieee_divide_by_zero,flag);call require(.not.flag,'product zero-divide flag clear')
  call ieee_get_flag(ieee_overflow,flag);call require(.not.flag,'product overflow flag clear')
 end do
 close(u);print *,'IEEE product NumPy references passed',n,nans,infs,subnormal
end program
