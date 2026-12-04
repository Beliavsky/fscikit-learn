! Internal labels/reductions shared by sklearn 1.6.1 clustering metrics.
! LabelEncoder/NumPy BSD attribution is retained; typed sorting adapters are MIT.
module sklearn_cluster_metrics_core
 use sklearn_common,only:dp,require
 use sklearn_label_encoding,only:real_label_encoder,string_label_encoder
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::iso_fortran_env,only:int64,real32
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 private
 public::integer_codes,encode_labels,numpy_sum
contains
 function integer_codes(labels)result(codes)
  integer(int64),intent(in)::labels(:)
  integer,allocatable::codes(:)
  integer(int64),allocatable::values(:),work(:)
  integer::n,width,start,middle,last,left,right,i,k,count_,lo,hi
  n=size(labels);values=labels;allocate(work(n),codes(n));width=1
  do while(width<n)
   start=1
   do while(start<=n)
    middle=start+min(width,n-start+1)-1;last=middle+min(width,n-middle)
    left=start;right=middle+1
    do k=start,last
     if(left>middle)then
      work(k)=values(right);right=right+1
     else if(right>last)then
      work(k)=values(left);left=left+1
     else if(values(right)<values(left))then
      work(k)=values(right);right=right+1
     else
      work(k)=values(left);left=left+1
     end if
    end do
    start=last+1
   end do
   values=work
   if(width>n/2)exit
   width=2*width
  end do
  count_=0
  do i=1,n
   if(count_>0)then
    if(values(i)==values(count_))cycle
   end if
   count_=count_+1;values(count_)=values(i)
  end do
  do i=1,n
   lo=1;hi=count_
   do while(lo<hi)
    middle=lo+(hi-lo)/2
    if(values(middle)<labels(i))then
     lo=middle+1
    else
     hi=middle
    end if
   end do
   codes(i)=lo
  end do
 end function
 function vector_codes(labels)result(codes)
  class(*),intent(in)::labels(:)
  integer,allocatable::codes(:)
  type(real_label_encoder)::real_encoder
  type(string_label_encoder)::string_encoder
  select type(labels)
  type is(integer);codes=integer_codes(int(labels,int64))
  type is(integer(int64));codes=integer_codes(labels)
  type is(real(dp))
   call require(all(ieee_is_finite(labels)),'clustering labels must be finite')
   codes=real_encoder%fit_transform(labels)+1
  type is(real(real32))
   call require(all(ieee_is_finite(labels)),'clustering labels must be finite')
   codes=real_encoder%fit_transform(real(labels,dp))+1
  type is(logical);codes=integer_codes(int(merge(1,0,labels),int64))
  type is(character(*));codes=string_encoder%fit_transform(labels)+1
  type is(feature_string);codes=string_encoder%fit_transform(labels)+1
  class default;call require(.false.,'unsupported clustering label type')
  end select
 end function
 function encode_labels(labels,n)result(codes)
  class(*),intent(in)::labels(..)
  integer,intent(in)::n
  integer,allocatable::codes(:)
  select rank(labels)
  rank(1)
   call require(size(labels)==n,'clustering label count mismatch');codes=vector_codes(labels)
  rank(2)
   call require(size(labels,1)==n.and.size(labels,2)==1,'clustering labels require a vector or single column')
   codes=vector_codes(labels(:,1))
  rank default;call require(.false.,'clustering labels require a vector or single column')
  end select
 end function
 recursive real(dp)function numpy_sum(x)result(total)
  real(dp),intent(in)::x(:)
  real(dp)::part(8)
  integer::n,i,j,whole,split
  n=size(x);total=-0._dp
  if(n<8)then
   do i=1,n
    total=total+x(i)
   end do
  else if(n<=128)then
   part=x(:8);whole=n-mod(n,8)
   do i=9,whole,8
    do j=1,8
     part(j)=part(j)+x(i+j-1)
    end do
   end do
   total=((part(1)+part(2))+(part(3)+part(4)))+((part(5)+part(6))+(part(7)+part(8)))
   do i=whole+1,n
    total=total+x(i)
   end do
  else
   split=n/2;split=split-mod(split,8);total=numpy_sum(x(:split))+numpy_sum(x(split+1:))
  end if
  total=0._dp+total
 end function
end module
