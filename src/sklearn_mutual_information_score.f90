! sklearn 1.6.1 metrics/cluster/_supervised.py mutual_info_score (BSD).
! Typed binding, compact canonical counts and modular int64 arithmetic are MIT.
module sklearn_mutual_information_score
 use sklearn_common,only:dp,require
 use sklearn_cluster_metrics_core,only:encode_labels,integer_codes,numpy_sum
 use sklearn_feature_extraction,only:feature_string
 use sklearn_sparse,only:csr_matrix
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 private
 public::mutual_info_score
 integer(int64),parameter::base=65536_int64,minimum=-huge(1_int64)-1
contains
 subroutine arraylike_parameter(labels)
  class(*),intent(in)::labels(..)
  ! Source's outer parameter validator still runs with a supplied contingency.
  ! Array shape/content are ignored, but a scalar numeric label is not array-like.
  select rank(labels)
  rank(0)
   select type(labels)
   type is(csr_matrix)
   class default;call require(.false.,'mutual information label parameter must be array-like')
   end select
  rank default
  end select
 end subroutine
 integer(int64)function wrap_add(a,b)result(c)
  integer(int64),intent(in)::a,b
  integer(int64)::carry,digit
  integer::i
  carry=0;c=0
  do i=0,3
   digit=ibits(a,16*i,16)+ibits(b,16*i,16)+carry
   c=ior(c,ishft(mod(digit,base),16*i));carry=digit/base
  end do
 end function
 integer(int64)function wrap_product(a,b)result(c)
  integer(int64),intent(in)::a,b
  integer(int64)::digits(0:3),carry
  integer::i,j
  digits=0
  do i=0,3
   do j=0,3-i
    digits(i+j)=digits(i+j)+ibits(a,16*i,16)*ibits(b,16*j,16)
   end do
  end do
  carry=0;c=0
  do i=0,3
   carry=carry+digits(i);c=ior(c,ishft(mod(carry,base),16*i));carry=carry/base
  end do
 end function
 integer(int64)function count_value(x,check_finite)result(value)
  class(*),intent(in)::x
  logical,intent(in)::check_finite
  real(dp)::v
  select type(x)
  type is(integer);value=int(x,int64);return
  type is(integer(int64));value=x;return
  type is(logical);value=0;if(x)value=1
   return
  type is(real(dp));v=x
  type is(real(real32));v=real(x,dp)
  class default;call require(.false.,'mutual information contingency needs numeric or logical counts')
  end select
  if(check_finite)call require(ieee_is_finite(v),'mutual information dense contingency must be finite')
  value=minimum
  ! NumPy float-to-int64 casts use INT64_MIN for nonfinite/out-of-range values.
  if(.not.ieee_is_finite(v))return
  if(v>=9223372036854775808._dp.or.v< -9223372036854775808._dp)return
  value=int(v,int64)
 end function
 function label_codes(labels)result(codes)
  class(*),intent(in)::labels(..)
  integer,allocatable::codes(:)
  select rank(labels)
  rank(1)
   if(size(labels)>0)then
    codes=encode_labels(labels,size(labels))
   else
    select type(labels)
    type is(integer)
    type is(integer(int64))
    type is(real(dp))
    type is(real(real32))
    type is(logical)
    type is(character(*))
    type is(feature_string)
    class default;call require(.false.,'unsupported mutual information label type')
    end select
    allocate(codes(0))
   end if
  rank default;call require(.false.,'mutual information labels must be one-dimensional')
  end select
 end function
 subroutine sort_cells(keys,values)
  integer(int64),intent(inout)::keys(:),values(:)
  integer::i,last
  integer(int64)::temp
  do i=size(keys)/2,1,-1
   call sift(i,size(keys))
  end do
  do last=size(keys),2,-1
   temp=keys(1);keys(1)=keys(last);keys(last)=temp
   temp=values(1);values(1)=values(last);values(last)=temp
   call sift(1,last-1)
  end do
 contains
  subroutine sift(first,last)
   integer,intent(in)::first,last
   integer::root,child
   integer(int64)::temp
   root=first
   do while(root<=last/2)
    child=2*root
    if(child<last)then
     if(keys(child)<keys(child+1))child=child+1
    end if
    if(keys(root)>=keys(child))exit
    temp=keys(root);keys(root)=keys(child);keys(child)=temp
    temp=values(root);values(root)=values(child);values(child)=temp
    root=child
   end do
  end subroutine
 end subroutine
 subroutine canonicalize(keys,values)
  integer(int64),allocatable,intent(inout)::keys(:),values(:)
  integer::i,k,n
  call sort_cells(keys,values);n=size(keys);k=0
  do i=1,n
   if(k>0)then
    if(keys(i)==keys(k))then
     values(k)=wrap_add(values(k),values(i));cycle
    end if
   end if
   k=k+1;keys(k)=keys(i);values(k)=values(i)
  end do
  n=k;k=0
  do i=1,n
   if(values(i)==0)cycle
   k=k+1;keys(k)=keys(i);values(k)=values(i)
  end do
  keys=keys(:k);values=values(:k)
 end subroutine
 subroutine from_labels(a,b,keys,values,nr,nc)
  class(*),intent(in)::a(..),b(..)
  integer(int64),allocatable,intent(out)::keys(:),values(:)
  integer,intent(out)::nr,nc
  integer,allocatable::ca(:),cb(:)
  integer::i,n
  ca=label_codes(a);cb=label_codes(b)
  n=size(ca);call require(n==size(cb),'mutual information label count mismatch')
  nr=0;nc=0
  if(n>0)then
   nr=maxval(ca);nc=maxval(cb)
  end if
  allocate(keys(n),values(n));values=1
  do i=1,n
   keys(i)=int(ca(i)-1,int64)*int(nc,int64)+int(cb(i)-1,int64)
  end do
 end subroutine
 subroutine from_contingency(table,keys,values,nr,nc)
  class(*),intent(in)::table(..)
  integer(int64),allocatable,intent(out)::keys(:),values(:)
  integer,intent(out)::nr,nc
  integer::i,j,k
  select rank(table)
  rank(0)
   select type(table)
   type is(csr_matrix)
    call table%validate();nr=table%n_rows;nc=table%n_cols
    allocate(keys(table%nnz()),values(table%nnz()))
    do i=1,nr
     do k=table%indptr(i),table%indptr(i+1)-1
      keys(k)=int(i-1,int64)*int(nc,int64)+int(table%indices(k)-1,int64)
      ! Sparse check_array casts before checking the resulting integer data.
      values(k)=count_value(table%data(k),.false.)
     end do
    end do
   class default;call require(.false.,'mutual information contingency must be a matrix or CSR')
   end select
  rank(2)
   nr=size(table,1);nc=size(table,2)
   allocate(keys(size(table)),values(size(table)));k=0
   do i=1,nr
    do j=1,nc
     k=k+1;keys(k)=int(i-1,int64)*int(nc,int64)+int(j-1,int64)
     values(k)=count_value(table(i,j),.true.)
    end do
   end do
  rank default;call require(.false.,'mutual information contingency must be a matrix or CSR')
  end select
  call require(nr>0.and.nc>0,'mutual information contingency must have nonempty axes')
 end subroutine
 real(dp)function information(keys,values,nr,nc)result(score)
  integer(int64),intent(in)::keys(:),values(:)
  integer,intent(in)::nr,nc
  integer,allocatable::rows(:),columns(:)
  integer(int64),allocatable::a(:),b(:)
  integer(int64)::total,outer
  real(dp),allocatable::terms(:)
  real(dp)::mass,logn
  integer::i,n,ar,bc
  score=0
  if(nr==1.or.nc==1)return
  n=size(keys);total=0
  do i=1,n
   total=wrap_add(total,values(i))
  end do
  call require(total>0,'mutual information contingency total has a logarithm domain error')
  rows=integer_codes(keys/int(nc,int64));columns=integer_codes(mod(keys,int(nc,int64)))
  ar=0;bc=0
  if(n>0)then
   ar=maxval(rows);bc=maxval(columns)
  end if
  allocate(a(ar),b(bc),terms(n));a=0;b=0
  do i=1,n
   a(rows(i))=wrap_add(a(rows(i)),values(i));b(columns(i))=wrap_add(b(columns(i)),values(i))
  end do
  logn=log(real(total,dp))
  do i=1,n
   mass=real(values(i),dp)/real(total,dp);outer=wrap_product(a(rows(i)),b(columns(i)))
   terms(i)=mass*(log(real(values(i),dp))-logn)+mass*(-log(real(outer,dp))+logn+logn)
   if(abs(terms(i))<epsilon(1._dp))terms(i)=0
  end do
  score=numpy_sum(terms)
  if(.not.ieee_is_nan(score))score=max(0._dp,score)
 end function
 real(dp)function mutual_info_score(labels_true,labels_pred,contingency)result(score)
  class(*),intent(in),optional::labels_true(..),labels_pred(..),contingency(..)
  integer(int64),allocatable::keys(:),values(:)
  integer::nr,nc
  logical::flags(size(ieee_all)),modes(size(ieee_all))
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call ieee_set_halting_mode(ieee_all,.false.)
  if(present(contingency))then
   if(present(labels_true))call arraylike_parameter(labels_true)
   if(present(labels_pred))call arraylike_parameter(labels_pred)
   call from_contingency(contingency,keys,values,nr,nc)
  else
   call require(present(labels_true).and.present(labels_pred),'mutual information requires two label vectors or contingency')
   call from_labels(labels_true,labels_pred,keys,values,nr,nc)
  end if
  call canonicalize(keys,values);score=information(keys,values,nr,nc)
  call ieee_set_halting_mode(ieee_all,modes);call ieee_set_flag(ieee_all,flags)
 end function
end module
