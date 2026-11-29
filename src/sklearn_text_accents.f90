! sklearn 1.6.1 feature_extraction/text.py strip_accents_{unicode,ascii} contracts.
! BSD-3-Clause source attribution: THIRD_PARTY_NOTICES.md.
! Original Fortran mechanics are MIT; generated Unicode/Python data retain notices.
module sklearn_text_accents
  use sklearn_common,only:require
  use sklearn_unicode_text,only:unicode_decode,unicode_encode
  use sklearn_accent_tables
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  private
  public::strip_accents_unicode,strip_accents_ascii,strip_accent_points
contains
  function strip_accents_unicode(text)result(out)
    character(*),intent(in)::text
    character(:),allocatable::out
    out=unicode_encode(strip_accent_points(unicode_decode(text),.false.))
  end function
  function strip_accents_ascii(text)result(out)
    character(*),intent(in)::text
    character(:),allocatable::out
    out=unicode_encode(strip_accent_points(unicode_decode(text),.true.))
  end function
  function strip_accent_points(points,ascii_only)result(out)
    integer,intent(in)::points(:)
    logical,intent(in)::ascii_only
    integer,allocatable::out(:),buffer(:)
    integer::i,cp,lo,hi,mid,which,j,n,syllable,trailing
    call require(size(points,kind=int64)*accent_max_expansion<huge(0),'accent-stripped text exceeds native range')
    allocate(buffer(size(points)*accent_max_expansion));n=0
    do i=1,size(points)
      cp=points(i)
      call require(cp>=0.and.cp<=1114111.and..not.(cp>=55296.and.cp<=57343),'invalid Unicode scalar value')
      ! Unicode algorithmic Hangul NFKD decomposition into L, V and optional T.
      if(cp>=44032.and.cp<=55203)then
        if(ascii_only)cycle
        syllable=cp-44032
        n=n+1;buffer(n)=4352+syllable/588
        n=n+1;buffer(n)=4449+mod(syllable,588)/28
        trailing=mod(syllable,28)
        if(trailing/=0)then
          n=n+1;buffer(n)=4519+trailing
        end if
        cycle
      end if
      lo=1;hi=size(accent_keys);which=0
      do while(lo<=hi)
        mid=lo+(hi-lo)/2
        if(accent_keys(mid)<cp)then
          lo=mid+1
        else if(accent_keys(mid)>cp)then
          hi=mid-1
        else
          which=mid;exit
        end if
      end do
      if(which==0)then
        if(ascii_only.and.cp>127)cycle
        n=n+1;buffer(n)=cp
      else
        do j=accent_offsets(which),accent_offsets(which+1)-1
          if(ascii_only.and.accent_data(j)>127)cycle
          n=n+1;buffer(n)=accent_data(j)
        end do
      end if
    end do
    ! NFKD canonically reorders nonzero combining classes. Both stripping
    ! modes discard every such character, so no surviving output is reordered.
    ! Retain class-zero marks, controls and compatibility expansions as Source.
    out=buffer(:n)
  end function
end module
