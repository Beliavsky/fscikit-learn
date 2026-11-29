! Unicode 15.1 text mechanics for sklearn analyzers. Native code is MIT.
! Property data and Python lowercase contracts retain their upstream notices.
module sklearn_unicode_text
  use sklearn_common,only:require
  use sklearn_unicode_tables
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  private
  public::unicode_decode,unicode_encode,unicode_lower,unicode_word,unicode_space,unicode_cased,unicode_ignorable
contains
  logical function in_ranges(cp,first,last)result(found)
    integer,intent(in)::cp,first(:),last(:)
    integer::lo,hi,mid
    lo=1;hi=size(first);found=.false.
    do while(lo<=hi)
      mid=lo+(hi-lo)/2
      if(cp<first(mid))then
        hi=mid-1
      else if(cp>last(mid))then
        lo=mid+1
      else
        found=.true.;return
      end if
    end do
  end function
  logical function unicode_word(cp)result(found)
    integer,intent(in)::cp
    found=in_ranges(cp,word_first,word_last)
  end function
  logical function unicode_space(cp)result(found)
    integer,intent(in)::cp
    found=in_ranges(cp,space_first,space_last)
  end function
  logical function unicode_cased(cp)result(found)
    integer,intent(in)::cp
    found=in_ranges(cp,cased_first,cased_last)
  end function
  logical function unicode_ignorable(cp)result(found)
    integer,intent(in)::cp
    found=in_ranges(cp,ignorable_first,ignorable_last)
  end function
  function unicode_decode(text)result(points)
    character(*),intent(in)::text
    integer,allocatable::points(:),buffer(:)
    integer::i,j,n,cp,byte,count
    call require(len(text)<huge(0),'text byte length exceeds native range')
    allocate(buffer(len(text)));i=1;count=0
    do while(i<=len(text))
      byte=iachar(text(i:i))
      if(byte<=127)then
        cp=byte;n=1
      else if(byte>=194.and.byte<=223)then
        cp=byte-192;n=2
      else if(byte>=224.and.byte<=239)then
        cp=byte-224;n=3
      else if(byte>=240.and.byte<=244)then
        cp=byte-240;n=4
      else
        call require(.false.,'text input must be valid UTF-8');cp=0;n=1
      end if
      call require(n<=len(text)-i+1,'text input must be valid UTF-8')
      do j=1,n-1
        byte=iachar(text(i+j:i+j))
        call require(byte>=128.and.byte<=191,'text input must be valid UTF-8');cp=64*cp+byte-128
      end do
      if(n==3)call require(cp>=2048.and..not.(cp>=55296.and.cp<=57343),'text input must be valid UTF-8')
      if(n==4)call require(cp>=65536.and.cp<=1114111,'text input must be valid UTF-8')
      count=count+1;buffer(count)=cp;i=i+n
    end do
    points=buffer(:count)
  end function
  function unicode_encode(points)result(text)
    integer,intent(in)::points(:)
    character(:),allocatable::text
    integer(int64)::bytes
    integer::i,k,cp
    bytes=0
    do i=1,size(points)
      cp=points(i)
      call require(cp>=0.and.cp<=1114111.and..not.(cp>=55296.and.cp<=57343),'invalid Unicode scalar value')
      if(cp<=127)then
        bytes=bytes+1
      else if(cp<=2047)then
        bytes=bytes+2
      else if(cp<=65535)then
        bytes=bytes+3
      else
        bytes=bytes+4
      end if
      call require(bytes<huge(0),'encoded text exceeds native range')
    end do
    allocate(character(int(bytes))::text);k=0
    do i=1,size(points)
      cp=points(i)
      if(cp<=127)then
        text(k+1:k+1)=achar(cp);k=k+1
      else if(cp<=2047)then
        text(k+1:k+1)=achar(192+cp/64);text(k+2:k+2)=achar(128+mod(cp,64));k=k+2
      else if(cp<=65535)then
        text(k+1:k+1)=achar(224+cp/4096);text(k+2:k+2)=achar(128+mod(cp/64,64))
        text(k+3:k+3)=achar(128+mod(cp,64));k=k+3
      else
        text(k+1:k+1)=achar(240+cp/262144);text(k+2:k+2)=achar(128+mod(cp/4096,64))
        text(k+3:k+3)=achar(128+mod(cp/64,64));text(k+4:k+4)=achar(128+mod(cp,64));k=k+4
      end if
    end do
  end function
  logical function final_sigma(points,at)result(final)
    integer,intent(in)::points(:),at
    integer::i
    final=.false.;i=at-1
    do while(i>=1)
      if(.not.unicode_ignorable(points(i)))exit
      i=i-1
    end do
    if(i<1)return
    if(.not.unicode_cased(points(i)))return
    i=at+1
    do while(i<=size(points))
      if(.not.unicode_ignorable(points(i)))exit
      i=i+1
    end do
    final=.true.
    if(i<=size(points))final=.not.unicode_cased(points(i))
  end function
  function unicode_lower(points)result(out)
    integer,intent(in)::points(:)
    integer,allocatable::out(:),buffer(:)
    integer::i,lo,hi,mid,which,j,n
    call require(size(points,kind=int64)*lower_max_expansion<huge(0),'lowercase text exceeds native range')
    allocate(buffer(size(points)*lower_max_expansion));n=0
    do i=1,size(points)
      if(points(i)==931)then
        if(final_sigma(points,i))then
          n=n+1;buffer(n)=962;cycle
        end if
      end if
      lo=1;hi=size(lower_keys);which=0
      do while(lo<=hi)
        mid=lo+(hi-lo)/2
        if(lower_keys(mid)<points(i))then
          lo=mid+1
        else if(lower_keys(mid)>points(i))then
          hi=mid-1
        else
          which=mid;exit
        end if
      end do
      if(which==0)then
        n=n+1;buffer(n)=points(i)
      else
        do j=lower_offsets(which),lower_offsets(which+1)-1
          n=n+1;buffer(n)=lower_data(j)
        end do
      end if
    end do
    out=buffer(:n)
  end function
end module
