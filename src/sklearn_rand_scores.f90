! sklearn 1.6.1 metrics/cluster/_supervised.py Rand indices (BSD-3-Clause).
! Portable limb arithmetic, typed labels and IEEE adapters are original MIT.
module sklearn_rand_scores
 use sklearn_common,only:dp,require
 use sklearn_cluster_metrics_core,only:encode_labels
 use sklearn_cluster_information,only:pair_confusion_matrix
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::rand_score,adjusted_rand_score
 integer(int64),parameter::base=65536_int64
contains
 function codes(labels)result(value)
  class(*),intent(in)::labels(..)
  integer,allocatable::value(:)
  select rank(labels)
  rank(1)
   if(size(labels)==0)then
    ! Empty allocatable polymorphic descriptors need no sorting/encoding.
    ! Retain type validation even when there are no elements to inspect.
    select type(labels)
    type is(integer)
    type is(integer(int64))
    type is(real(dp))
    type is(real(real32))
    type is(logical)
    type is(character(*))
    type is(feature_string)
    class default;call require(.false.,'unsupported clustering label type')
    end select
    allocate(value(0))
   else
    value=encode_labels(labels,size(labels))
   end if
  rank default;call require(.false.,'Rand labels must be one-dimensional')
  end select
 end function
 function pairs(y,p)result(table)
  class(*),intent(in)::y(..),p(..)
  integer(int64)::table(2,2)
  integer,allocatable::a(:),b(:)
  a=codes(y);b=codes(p)
  table=pair_confusion_matrix(a,b)
 end function
 function product(a,b)result(c)
  ! Nonnegative int64 counts: four base-2**16 digits each, eight for products.
  integer(int64),intent(in)::a,b
  integer(int64)::c(0:7),x(0:3),y(0:3),carry
  integer::i,j
  do i=0,3
   x(i)=ibits(a,16*i,16);y(i)=ibits(b,16*i,16)
  end do
  c=0
  do i=0,3
   do j=0,3
    c(i+j)=c(i+j)+x(i)*y(j)
   end do
  end do
  carry=0
  do i=0,7
   carry=carry+c(i);c(i)=mod(carry,base);carry=carry/base
  end do
 end function
 function add(a,b)result(c)
  integer(int64),intent(in)::a(0:7),b(0:7)
  integer(int64)::c(0:7),carry
  integer::i
  carry=0
  do i=0,7
   carry=carry+a(i)+b(i);c(i)=mod(carry,base);carry=carry/base
  end do
 end function
 real(dp)function difference_real(a,b)result(value)
  integer(int64),intent(in)::a(0:7),b(0:7)
  integer(int64)::c(0:7),borrow
  integer::i,sign_
  sign_=1
  do i=7,0,-1
   if(a(i)==b(i))cycle
   if(a(i)<b(i))sign_=-1
   exit
  end do
  borrow=0
  do i=0,7
   c(i)=int(sign_,int64)*(a(i)-b(i))-borrow;borrow=0
   if(c(i)<0)then
    c(i)=c(i)+base;borrow=1
   end if
  end do
  value=real(sign_,dp)*wide_real(c)
 end function
 real(dp)function wide_real(a)result(value)
  ! Convert the exact nonnegative integer once, round-to-nearest ties-to-even.
  ! Rounding each limb separately would lose Python's integer-ratio behavior.
  integer(int64),intent(in)::a(0:7)
  integer(int64)::mantissa
  integer::bits_,i,shift
  logical::guard,sticky
  bits_=0
  do i=127,0,-1
   if(btest(a(i/16),mod(i,16)))then
    bits_=i+1;exit
   end if
  end do
  shift=max(0,bits_-53);mantissa=0
  do i=bits_-1,shift,-1
   mantissa=2*mantissa
   if(btest(a(i/16),mod(i,16)))mantissa=mantissa+1
  end do
  if(shift>0)then
   guard=btest(a((shift-1)/16),mod(shift-1,16));sticky=.false.
   do i=0,shift-2
    if(btest(a(i/16),mod(i,16)))sticky=.true.
   end do
   if(guard.and.(sticky.or.btest(mantissa,0)))mantissa=mantissa+1
  end if
  value=scale(real(mantissa,dp),shift)
 end function
 real(dp)function rand_score(y,p)result(value)
  class(*),intent(in)::y(..),p(..)
  integer(int64)::table(2,2),numerator,denominator
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  table=pairs(y,p);numerator=table(1,1)+table(2,2);denominator=sum(table)
  value=1
  if(numerator/=denominator.and.denominator/=0)value=real(numerator,dp)/real(denominator,dp)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
 real(dp)function adjusted_rand_score(y,p)result(value)
  class(*),intent(in)::y(..),p(..)
  integer(int64)::table(2,2),tn,fp,fn,tp,denominator(0:7)
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  table=pairs(y,p);tn=table(1,1);fp=table(1,2);fn=table(2,1);tp=table(2,2)
  value=1
  if(fn/=0.or.fp/=0)then
   denominator=add(product(tp+fn,fn+tn),product(tp+fp,fp+tn))
   value=2._dp*difference_real(product(tp,tn),product(fn,fp))/wide_real(denominator)
  end if
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
end module
