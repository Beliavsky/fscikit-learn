! sklearn 1.6.1 datasets/_base.py load_files contract (retained BSD notices).
! Native owned storage, filesystem bindings and decoding are MIT contributions.
module sklearn_file_datasets
  use sklearn_common,only:require
  use sklearn_feature_extraction,only:feature_string
  use sklearn_legacy_rng,only:legacy_random_state
  use, intrinsic::iso_c_binding,only:c_ptr,c_char,c_int,c_size_t,c_null_char,c_associated,c_f_pointer
  use, intrinsic::iso_fortran_env,only:int8,int16,int64
  implicit none
  private
  public::file_dataset,load_files
  type::file_dataset
    type(feature_string),allocatable::data(:),filenames(:),target_names(:)
    integer,allocatable::target(:)
    character(:),allocatable::description
  end type
  type::file_group
    type(feature_string),allocatable::names(:)
  end type
  interface
    function directory_list(path) bind(C,name='fsk_directory_list') result(handle)
      import c_char,c_ptr
      character(kind=c_char),intent(in)::path(*)
      type(c_ptr)::handle
    end function
    function directory_status(handle) bind(C,name='fsk_directory_status') result(status)
      import c_ptr,c_int
      type(c_ptr),value::handle
      integer(c_int)::status
    end function
    function directory_count(handle) bind(C,name='fsk_directory_count') result(count)
      import c_ptr,c_size_t
      type(c_ptr),value::handle
      integer(c_size_t)::count
    end function
    function directory_name(handle,index,length) bind(C,name='fsk_directory_name') result(bytes)
      import c_ptr,c_size_t
      type(c_ptr),value::handle
      integer(c_size_t),value::index
      integer(c_size_t),intent(out)::length
      type(c_ptr)::bytes
    end function
    function directory_isdir(handle,index) bind(C,name='fsk_directory_isdir') result(value)
      import c_ptr,c_size_t,c_int
      type(c_ptr),value::handle
      integer(c_size_t),value::index
      integer(c_int)::value
    end function
    subroutine directory_free(handle) bind(C,name='fsk_directory_free')
      import c_ptr
      type(c_ptr),value::handle
    end subroutine
    function path_separator() bind(C,name='fsk_path_separator') result(value)
      import c_int
      integer(c_int)::value
    end function
    function read_file(path,bytes,length) bind(C,name='fsk_read_file') result(status)
      import c_char,c_ptr,c_size_t,c_int
      character(kind=c_char),intent(in)::path(*)
      type(c_ptr),intent(out)::bytes
      integer(c_size_t),intent(out)::length
      integer(c_int)::status
    end function
    subroutine bytes_free(bytes) bind(C,name='fsk_bytes_free')
      import c_ptr
      type(c_ptr),value::bytes
    end subroutine
  end interface
contains
  logical function before(a,b) result(value)
    character(*),intent(in)::a,b
    integer::n
    n=min(len(a),len(b))
    if(a(:n)==b(:n))then
      value=len(a)<=len(b)
    else
      value=a(:n)<b(:n)
    end if
  end function
  function join(path,name) result(full)
    character(*),intent(in)::path,name
    character(:),allocatable::full
    character::separator,last
    integer::n
    separator=achar(path_separator());n=len(path)
    if(n==0)then
      full=name;return
    end if
    last=path(n:n)
    if(last==separator.or.(separator==achar(92).and.last=='/'))then
      full=path//name
    else
      full=path//separator//name
    end if
  end function
  function copy_bytes(pointer,length) result(text)
    type(c_ptr),intent(in)::pointer
    integer(c_size_t),intent(in)::length
    character(:),allocatable::text
    character(kind=c_char),pointer::bytes(:)
    integer::i,n
    call require(length<=int(huge(n),c_size_t),'load_files string exceeds native working range')
    n=int(length);allocate(character(n)::text)
    if(n>0)then
      call c_f_pointer(pointer,bytes,[n])
      do i=1,n
        text(i:i)=bytes(i)
      end do
    end if
  end function
  recursive subroutine sort_order(names,order,work,first,last)
    type(feature_string),intent(in)::names(:)
    integer,intent(inout)::order(:),work(:)
    integer,intent(in)::first,last
    integer::middle,i,j,k
    if(first>=last)return
    middle=first+(last-first)/2
    call sort_order(names,order,work,first,middle)
    call sort_order(names,order,work,middle+1,last)
    i=first;j=middle+1
    do k=first,last
      if(i>middle)then
        work(k)=order(j);j=j+1
      else if(j>last)then
        work(k)=order(i);i=i+1
      else if(before(names(order(i))%text,names(order(j))%text))then
        work(k)=order(i);i=i+1
      else
        work(k)=order(j);j=j+1
      end if
    end do
    order(first:last)=work(first:last)
  end subroutine
  subroutine list_names(path,names,directories)
    character(*),intent(in)::path
    type(feature_string),allocatable,intent(out)::names(:)
    logical,allocatable,intent(out)::directories(:)
    type(c_ptr)::handle,pointer
    integer(c_size_t)::count,length
    integer,allocatable::order(:),work(:)
    integer::i,n,status
    call require(index(path,c_null_char)==0,'load_files path contains a null byte')
    handle=directory_list(path//c_null_char)
    call require(c_associated(handle),'load_files directory allocation failed')
    status=directory_status(handle)
    if(status/=0)then
      call directory_free(handle);call require(.false.,'load_files cannot list directory')
    end if
    count=directory_count(handle)
    call require(count<=int(huge(n),c_size_t),'load_files directory exceeds native working range')
    n=int(count);allocate(names(n),directories(n),order(n),work(n))
    do i=1,n
      pointer=directory_name(handle,int(i-1,c_size_t),length)
      names(i)%text=copy_bytes(pointer,length)
      directories(i)=directory_isdir(handle,int(i-1,c_size_t))/=0
    end do
    call directory_free(handle)
    order=[(i,i=1,n)];call sort_order(names,order,work,1,n)
    names=names(order);directories=directories(order)
  end subroutine
  logical function includes(values,text) result(found)
    type(feature_string),intent(in)::values(:)
    character(*),intent(in)::text
    integer::i
    found=.false.
    do i=1,size(values)
      call require(allocated(values(i)%text),'load_files filter strings must be allocated')
      if(len(values(i)%text)==len(text))then
        if(values(i)%text==text)found=.true.
      end if
    end do
  end function
  function extension(name) result(value)
    character(*),intent(in)::name
    character(:),allocatable::value
    integer::dot,i
    value='';dot=index(name,'.',back=.true.)
    do i=1,dot-1
      if(name(i:i)/='.')then
        value=name(dot:);return
      end if
    end do
  end function
  integer(int64) function read_unit(bytes,first,width,little) result(value)
    character(*),intent(in)::bytes
    integer,intent(in)::first,width
    logical,intent(in)::little
    integer(int64)::factor
    integer::j
    value=0;factor=1
    do j=0,width-1
      if(little)then
        value=value+int(iachar(bytes(first+j:first+j)),int64)*factor
        factor=factor*256_int64
      else
        value=value*256_int64+iachar(bytes(first+j:first+j))
      end if
    end do
  end function
  subroutine put_scalar(buffer,used,value)
    character(*),intent(inout)::buffer
    integer,intent(inout)::used
    integer(int64),intent(in)::value
    if(value<128)then
      buffer(used+1:used+1)=achar(int(value));used=used+1
    else if(value<2048)then
      buffer(used+1:used+2)=achar(192+int(value/64))//achar(128+int(mod(value,64_int64)));used=used+2
    else if(value<65536)then
      buffer(used+1:used+3)=achar(224+int(value/4096))//achar(128+int(mod(value/64,64_int64)))// &
        achar(128+int(mod(value,64_int64)));used=used+3
    else
      buffer(used+1:used+4)=achar(240+int(value/262144))//achar(128+int(mod(value/4096,64_int64)))// &
        achar(128+int(mod(value/64,64_int64)))//achar(128+int(mod(value,64_int64)));used=used+4
    end if
  end subroutine
  function decode_extended(bytes,tag,policy) result(text)
    character(*),intent(in)::bytes,policy
    integer,intent(in)::tag
    character(:),allocatable::text,buffer
    ! CPython encodings/cp1252.py mapping; existing PSF notice retained.
    integer,parameter::windows_points(32)=[8364,-1,8218,402,8222,8230,8224,8225,710,8240,352,8249,338,-1,381,-1, &
      -1,8216,8217,8220,8221,8226,8211,8212,732,8482,353,8250,339,-1,382,376]
    integer(int8)::native(2)
    integer(int64)::value,following
    integer::n,i,width,used,consumed
    logical::little,valid
    n=len(bytes);call require(n<=huge(n)/3,'load_files decoded text exceeds native working range')
    allocate(character(3*n)::buffer);used=0;i=1
    native=transfer(1_int16,native);little=native(1)==1_int8
    if(tag==3.or.tag==6)little=.true.
    if(tag==4.or.tag==7)little=.false.
    width=2;if(tag>=5)width=4
    if(tag==2.and.n>=2)then
      if(bytes(:2)==achar(255)//achar(254))then
        little=.true.;i=3
      else if(bytes(:2)==achar(254)//achar(255))then
        little=.false.;i=3
      end if
    end if
    if(tag==5.and.n>=4)then
      if(bytes(:4)==achar(255)//achar(254)//achar(0)//achar(0))then
        little=.true.;i=5
      else if(bytes(:4)==achar(0)//achar(0)//achar(254)//achar(255))then
        little=.false.;i=5
      end if
    end if
    do while(i<=n)
      valid=.true.;consumed=width
      if(tag==1)then
        consumed=1;value=iachar(bytes(i:i))
        if(value>=128.and.value<=159)value=windows_points(int(value)-127)
        valid=value>=0
      else if(n-i+1<width)then
        valid=.false.;consumed=n-i+1
      else
        value=read_unit(bytes,i,width,little)
        if(width==4)then
          valid=value<=1114111.and..not.(value>=55296.and.value<=57343)
        else if(value>=55296.and.value<=56319)then
          if(n-i+1<4)then
            valid=.false.;consumed=n-i+1
          else
            following=read_unit(bytes,i+2,2,little)
            if(following>=56320.and.following<=57343)then
              value=65536+(value-55296)*1024+(following-56320);consumed=4
            else
              valid=.false.
            end if
          end if
        else if(value>=56320.and.value<=57343)then
          valid=.false.
        end if
      end if
      if(valid)then
        call put_scalar(buffer,used,value)
      else
        call require(policy/='strict','load_files text decoding failed')
        if(policy=='replace')call put_scalar(buffer,used,65533_int64)
      end if
      i=i+consumed
    end do
    text=buffer(:used)
  end function
  function decode(bytes,encoding,policy) result(text)
    character(*),intent(in)::bytes,encoding,policy
    character(:),allocatable::text,buffer,key
    character(3),parameter::replacement=achar(239)//achar(191)//achar(189)
    integer::i,j,n,width,consumed,used,code,first,limit,tag
    logical::valid,latin,ascii,punctuation,utf8,signature
    key=''
    punctuation=.false.
    do i=1,len(encoding)
      code=iachar(encoding(i:i))
      if(code>=65.and.code<=90)code=code+32
      if((code>=97.and.code<=122).or.(code>=48.and.code<=57).or.code==46)then
        if(punctuation.and.len(key)>0)key=key//'_'
        key=key//achar(code);punctuation=.false.
      else
        punctuation=.true.
      end if
    end do
    tag=0
    select case(key)
    case('cp1252','1252','windows_1252')
      tag=1
    case('utf_16','utf16','u16')
      tag=2
    case('utf_16_le','utf_16le','unicodelittleunmarked')
      tag=3
    case('utf_16_be','utf_16be','unicodebigunmarked')
      tag=4
    case('utf_32','utf32','u32')
      tag=5
    case('utf_32_le','utf_32le')
      tag=6
    case('utf_32_be','utf_32be')
      tag=7
    end select
    if(tag>0)then
      text=decode_extended(bytes,tag,policy);return
    end if
    ! CPython 3.13 encodings normalization/aliases; retained PSF notice.
    latin=any(key==[character(20)::'latin_1','latin1','latin','l1','8859','cp819','csisolatin1','ibm819', &
      'iso8859','iso8859_1','iso_8859_1','iso_8859_1_1987','iso_ir_100'])
    ascii=any(key==[character(20)::'ascii','646','ansi_x3.4_1968','ansi_x3.4_1986','ansi_x3_4_1968','cp367', &
      'csascii','ibm367','iso646_us','iso_646.irv_1991','iso_ir_6','us','us_ascii'])
    utf8=any(key==[character(20)::'utf_8','utf8','cp65001','u8','utf','utf8_ucs2','utf8_ucs4'])
    signature=key=='utf_8_sig'
    call require(latin.or.ascii.or.utf8.or.signature,'load_files unsupported text encoding')
    n=len(bytes);limit=1
    if(latin)limit=2
    if(.not.latin.and.policy=='replace')limit=3
    call require(n<=huge(n)/limit,'load_files decoded text exceeds native working range')
    allocate(character(n*limit)::buffer);used=0;i=1
    if(signature.and.n>=3)then
      if(bytes(:3)==achar(239)//achar(187)//achar(191))i=4
    end if
    do while(i<=n)
      first=iachar(bytes(i:i))
      if(latin)then
        if(first<128)then
          used=used+1;buffer(used:used)=bytes(i:i)
        else
          buffer(used+1:used+2)=achar(192+first/64)//achar(128+mod(first,64));used=used+2
        end if
        i=i+1;cycle
      end if
      width=0
      if(first<128)width=1
      if(.not.ascii)then
        if(first>=194.and.first<=223)width=2
        if(first>=224.and.first<=239)width=3
        if(first>=240.and.first<=244)width=4
      end if
      consumed=1;valid=width>0
      do j=2,width
        if(i+j-1>n)then
          valid=.false.;exit
        end if
        code=iachar(bytes(i+j-1:i+j-1))
        if(code<128.or.code>191)then
          valid=.false.;exit
        end if
        if(j==2)then
          if((first==224.and.code<160).or.(first==237.and.code>=160).or. &
             (first==240.and.code<144).or.(first==244.and.code>=144))then
            valid=.false.;exit
          end if
        end if
        consumed=consumed+1
      end do
      if(valid)then
        buffer(used+1:used+width)=bytes(i:i+width-1);used=used+width
      else
        call require(policy/='strict','load_files text decoding failed')
        if(policy=='replace')then
          buffer(used+1:used+3)=replacement;used=used+3
        end if
      end if
      i=i+consumed
    end do
    text=buffer(:used)
  end function
  function load_files(container_path,description,categories,load_content,shuffle,encoding,decode_error, &
      random_state,allowed_extensions) result(dataset)
    character(*),intent(in)::container_path
    character(*),optional,intent(in)::description,encoding,decode_error
    type(feature_string),optional,intent(in)::categories(:),allowed_extensions(:)
    logical,optional,intent(in)::load_content,shuffle
    integer,optional,intent(in)::random_state
    type(file_dataset)::dataset
    type(feature_string),allocatable::folders(:),names(:)
    type(file_group),allocatable::groups(:)
    logical,allocatable::directories(:),selected(:)
    type(legacy_random_state)::rng
    type(c_ptr)::pointer
    integer(c_size_t)::length
    character(:),allocatable::root,path,bytes,policy
    integer,allocatable::order(:)
    integer(int64)::total
    integer::i,j,k,n,seed,temp,status
    logical::content,shuf
    root=trim(container_path);content=.true.;shuf=.true.;seed=0;policy='strict'
    if(present(load_content))content=load_content
    if(present(shuffle))shuf=shuffle
    if(present(random_state))seed=random_state
    if(present(decode_error))policy=decode_error
    call require(seed>=0,'load_files random_state must be nonnegative')
    call require((len(policy)==6.and.(policy=='strict'.or.policy=='ignore')).or. &
      (len(policy)==7.and.policy=='replace'),'load_files unknown decode_error')
    call require(len(root)>0,'load_files container path must be nonempty')
    call list_names(root,folders,directories)
    selected=directories
    if(present(categories))then
      do i=1,size(folders)
        selected(i)=selected(i).and.includes(categories,folders(i)%text)
      end do
    end if
    dataset%target_names=pack(folders,selected);allocate(groups(size(dataset%target_names)))
    total=0_int64
    do i=1,size(groups)
      path=join(root,dataset%target_names(i)%text)
      call list_names(path,names,directories)
      if(allocated(selected))deallocate(selected)
      allocate(selected(size(names)));selected=.true.
      if(present(allowed_extensions))then
        do j=1,size(names)
          selected(j)=includes(allowed_extensions,extension(names(j)%text))
        end do
      end if
      groups(i)%names=pack(names,selected);total=total+size(groups(i)%names,kind=int64)
    end do
    call require(total<=int(huge(n),int64),'load_files sample count exceeds native working range')
    n=int(total);allocate(dataset%filenames(n),dataset%target(n),order(n));k=0
    do i=1,size(groups)
      path=join(root,dataset%target_names(i)%text)
      do j=1,size(groups(i)%names)
        k=k+1;dataset%filenames(k)%text=join(path,groups(i)%names(j)%text);dataset%target(k)=i-1
      end do
    end do
    order=[(i,i=1,n)]
    if(shuf)then
      call rng%seed(seed)
      do i=n,2,-1
        j=rng%integer_index(i);temp=order(i);order(i)=order(j);order(j)=temp
      end do
      dataset%filenames=dataset%filenames(order);dataset%target=dataset%target(order)
    end if
    if(present(description))dataset%description=description
    if(content)then
      allocate(dataset%data(n))
      do i=1,n
        status=read_file(dataset%filenames(i)%text//c_null_char,pointer,length)
        call require(status==0,'load_files cannot read content')
        bytes=copy_bytes(pointer,length);call bytes_free(pointer)
        call move_alloc(bytes,dataset%data(i)%text)
      end do
      ! Source reads every binary file before beginning any text decoding.
      if(present(encoding))then
        do i=1,n
          dataset%data(i)%text=decode(dataset%data(i)%text,encoding,policy)
        end do
      end if
    end if
  end function
end module
