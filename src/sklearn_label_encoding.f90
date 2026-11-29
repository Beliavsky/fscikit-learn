! LabelEncoder contracts: sklearn 1.6.1 preprocessing/_label.py,
! utils/_encode.py (BSD-3-Clause; see THIRD_PARTY_NOTICES.md).
! Native typed adapters and merge sorting are original MIT contributions.
module sklearn_label_encoding
  use sklearn_common,only:dp,require
  use sklearn_feature_extraction,only:feature_string
  use, intrinsic::ieee_arithmetic,only:ieee_is_nan
  implicit none
  private
  public::real_label_encoder,string_label_encoder
  type::real_label_encoder
    real(dp),allocatable::classes_(:)
  contains
    procedure::fit=>real_fit
    procedure::fit_transform=>real_fit_transform
    procedure::transform=>real_transform
    procedure::inverse_transform=>real_inverse
  end type
  type::string_label_encoder
    type(feature_string),allocatable::classes_(:)
  contains
    procedure,private::string_fit,char_fit,string_transform,char_transform
    procedure,private::string_fit_transform,char_fit_transform
    generic::fit=>string_fit,char_fit
    generic::transform=>string_transform,char_transform
    generic::fit_transform=>string_fit_transform,char_fit_transform
    procedure::inverse_transform=>string_inverse
  end type
contains
  logical function real_less(a,b) result(less)
    real(dp),intent(in)::a,b
    less=.false.
    if(ieee_is_nan(a))return
    if(ieee_is_nan(b))then
      less=.true.
    else
      less=a<b
    end if
  end function
  logical function real_equal(a,b) result(equal)
    real(dp),intent(in)::a,b
    equal=.false.
    if(ieee_is_nan(a))then
      equal=ieee_is_nan(b)
    else if(.not.ieee_is_nan(b))then
      equal=a==b
    end if
  end function
  subroutine real_fit(self,y)
    class(real_label_encoder),intent(inout)::self
    real(dp),intent(in)::y(:)
    real(dp),allocatable::values(:),work(:)
    integer::n,width,start,mid,last,left,right,k,count,i
    n=size(y);values=y;allocate(work(n));width=1
    do while(width<n)
      start=1
      do while(start<=n)
        mid=start+min(width,n-start+1)-1;last=mid+min(width,n-mid)
        left=start;right=mid+1
        do k=start,last
          if(left>mid)then
            work(k)=values(right);right=right+1
          else if(right>last)then
            work(k)=values(left);left=left+1
          else if(real_less(values(right),values(left)))then
            work(k)=values(right);right=right+1
          else
            work(k)=values(left);left=left+1
          end if
        end do
        start=last+1
      end do
      values=work
      if(width>n/2)exit
      width=width*2
    end do
    count=0
    do i=1,n
      if(count>0)then
        if(real_equal(values(i),values(count)))cycle
      end if
      count=count+1;values(count)=values(i)
    end do
    self%classes_=values(:count)
  end subroutine
  function real_transform(self,y) result(z)
    class(real_label_encoder),intent(in)::self
    real(dp),intent(in)::y(:)
    integer::z(size(y)),i,left,right,mid
    call require(allocated(self%classes_),'label_encoder is not fitted')
    do i=1,size(y)
      left=1;right=size(self%classes_)+1
      do while(left<right)
        mid=left+(right-left)/2
        if(real_less(self%classes_(mid),y(i)))then
          left=mid+1
        else
          right=mid
        end if
      end do
      call require(left<=size(self%classes_),'unknown label')
      call require(real_equal(self%classes_(left),y(i)),'unknown label')
      z(i)=left-1
    end do
  end function
  function real_fit_transform(self,y) result(z)
    class(real_label_encoder),intent(inout)::self
    real(dp),intent(in)::y(:)
    integer::z(size(y))
    call self%fit(y);z=self%transform(y)
  end function
  function real_inverse(self,y) result(z)
    class(real_label_encoder),intent(in)::self
    integer,intent(in)::y(:)
    real(dp)::z(size(y))
    call require(allocated(self%classes_),'label_encoder is not fitted')
    call require(all(y>=0).and.all(y<size(self%classes_)),'invalid encoded label')
    z=self%classes_(y+1)
  end function
  logical function string_less(a,b) result(less)
    character(*),intent(in)::a,b
    integer::i
    less=.false.
    do i=1,min(len(a),len(b))
      if(iachar(a(i:i))==iachar(b(i:i)))cycle
      less=iachar(a(i:i))<iachar(b(i:i));return
    end do
    less=len(a)<len(b)
  end function
  subroutine check_strings(y)
    type(feature_string),intent(in)::y(:)
    integer::i
    do i=1,size(y)
      call require(allocated(y(i)%text),'label text is unallocated')
    end do
  end subroutine
  function wrap_chars(y) result(values)
    character(*),intent(in)::y(:)
    type(feature_string)::values(size(y))
    integer::i
    do i=1,size(y)
      values(i)%text=y(i)
    end do
  end function
  subroutine string_fit(self,y)
    class(string_label_encoder),intent(inout)::self
    type(feature_string),intent(in)::y(:)
    type(feature_string),allocatable::values(:),work(:)
    integer::n,width,start,mid,last,left,right,k,count,i
    call check_strings(y);n=size(y);values=y;allocate(work(n));width=1
    do while(width<n)
      start=1
      do while(start<=n)
        mid=start+min(width,n-start+1)-1;last=mid+min(width,n-mid)
        left=start;right=mid+1
        do k=start,last
          if(left>mid)then
            work(k)=values(right);right=right+1
          else if(right>last)then
            work(k)=values(left);left=left+1
          else if(string_less(values(right)%text,values(left)%text))then
            work(k)=values(right);right=right+1
          else
            work(k)=values(left);left=left+1
          end if
        end do
        start=last+1
      end do
      values=work
      if(width>n/2)exit
      width=width*2
    end do
    count=0
    do i=1,n
      if(count>0)then
        if(len(values(i)%text)==len(values(count)%text))then
          if(values(i)%text==values(count)%text)cycle
        end if
      end if
      count=count+1;values(count)=values(i)
    end do
    self%classes_=values(:count)
  end subroutine
  subroutine char_fit(self,y)
    class(string_label_encoder),intent(inout)::self
    character(*),intent(in)::y(:)
    call string_fit(self,wrap_chars(y))
  end subroutine
  function string_transform(self,y) result(z)
    class(string_label_encoder),intent(in)::self
    type(feature_string),intent(in)::y(:)
    integer::z(size(y)),i,left,right,mid
    call require(allocated(self%classes_),'label_encoder is not fitted');call check_strings(y)
    do i=1,size(y)
      left=1;right=size(self%classes_)+1
      do while(left<right)
        mid=left+(right-left)/2
        if(string_less(self%classes_(mid)%text,y(i)%text))then
          left=mid+1
        else
          right=mid
        end if
      end do
      call require(left<=size(self%classes_),'unknown label')
      call require(len(self%classes_(left)%text)==len(y(i)%text),'unknown label')
      call require(self%classes_(left)%text==y(i)%text,'unknown label')
      z(i)=left-1
    end do
  end function
  function char_transform(self,y) result(z)
    class(string_label_encoder),intent(in)::self
    character(*),intent(in)::y(:)
    integer::z(size(y))
    z=string_transform(self,wrap_chars(y))
  end function
  function string_fit_transform(self,y) result(z)
    class(string_label_encoder),intent(inout)::self
    type(feature_string),intent(in)::y(:)
    integer::z(size(y))
    call self%fit(y);z=self%transform(y)
  end function
  function char_fit_transform(self,y) result(z)
    class(string_label_encoder),intent(inout)::self
    character(*),intent(in)::y(:)
    integer::z(size(y))
    z=string_fit_transform(self,wrap_chars(y))
  end function
  function string_inverse(self,y) result(z)
    class(string_label_encoder),intent(in)::self
    integer,intent(in)::y(:)
    type(feature_string)::z(size(y))
    call require(allocated(self%classes_),'label_encoder is not fitted')
    call require(all(y>=0).and.all(y<size(self%classes_)),'invalid encoded label')
    z=self%classes_(y+1)
  end function
end module
