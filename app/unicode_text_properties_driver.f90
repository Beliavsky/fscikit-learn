program unicode_text_properties_driver
  use sklearn_unicode_text
  use sklearn_common,only:require
  use,intrinsic::iso_fortran_env,only:int32
  implicit none
  integer::cp,unit,flags
  integer,allocatable::lower(:),roundtrip(:)
  integer(int32)::record(6)
  character(1024)::path
  character(:),allocatable::encoded
  call get_command_argument(1,path);call require(len_trim(path)>0,'Unicode property output path required')
  open(newunit=unit,file=trim(path),access='stream',form='unformatted',status='replace')
  do cp=0,1114111
    flags=0
    if(unicode_word(cp))flags=flags+1
    if(unicode_space(cp))flags=flags+2
    if(unicode_cased(cp))flags=flags+4
    if(unicode_ignorable(cp))flags=flags+8
    lower=unicode_lower([cp]);record=[int(cp,int32),int(flags,int32),int(size(lower),int32),int(lower(1),int32),-1_int32,0_int32]
    if(size(lower)>1)record(5)=lower(2)
    if(cp<55296.or.cp>57343)then
      encoded=unicode_encode([cp]);roundtrip=unicode_decode(encoded)
      call require(size(roundtrip)==1,'Unicode scalar codec length');if(roundtrip(1)==cp)record(6)=1
    end if
    write(unit)record
  end do
  close(unit);print *,'Unicode property/codecs complete',1114112
end program
