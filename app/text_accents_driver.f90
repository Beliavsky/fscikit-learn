program text_accents_driver
  use sklearn_text_accents
  use sklearn_unicode_text,only:unicode_decode,unicode_encode
  use sklearn_common,only:require
  use,intrinsic::iso_fortran_env,only:int32,iostat_end
  implicit none
  character(1024)::input,output
  integer::unit,source,cp,n,status,count
  integer(int32),allocatable::points(:),u(:),a(:)
  call get_command_argument(1,input);call get_command_argument(2,output)
  call require(len_trim(output)>0,'accent output path required')
  open(newunit=unit,file=trim(output),access='stream',form='unformatted',status='replace')
  count=0
  if(trim(input)=='--all')then
    do cp=0,1114111
      if(cp>=55296.and.cp<=57343)cycle
      call process([cp]);write(unit)int(cp,int32),int(size(u),int32),int(size(a),int32),u,a
      count=count+1
    end do
  else
    open(newunit=source,file=trim(input),access='stream',form='unformatted',status='old')
    do
      read(source,iostat=status)n
      if(status==iostat_end)exit
      call require(status==0.and.n>=0,'invalid accent sequence input')
      allocate(points(n));read(source)points
      call process(points);write(unit)int(size(u),int32),int(size(a),int32),u,a
      deallocate(points);count=count+1
    end do
    close(source)
  end if
  close(unit);print *,'accent helpers and point paths PASS',count
contains
  subroutine process(p)
    integer,intent(in)::p(:)
    integer,allocatable::direct(:)
    character(:),allocatable::text
    text=unicode_encode(p)
    u=unicode_decode(strip_accents_unicode(text));a=unicode_decode(strip_accents_ascii(text))
    direct=strip_accent_points(p,.false.)
    call require(size(u)==size(direct),'Unicode accent helper length')
    call require(all(u==direct),'Unicode accent helper data')
    direct=strip_accent_points(p,.true.)
    call require(size(a)==size(direct),'ASCII accent helper length')
    call require(all(a==direct),'ASCII accent helper data')
  end subroutine
end program
