! SVMlight I/O contracts: sklearn 1.6.1 datasets/_svmlight_format_io.py
! and _svmlight_format_fast.pyx (BSD-3-Clause). Native storage is MIT.
module sklearn_svmlight
  use sklearn_common, only: dp,require,argsort
  use sklearn_sparse, only: csr_matrix,csr_from_dense
  use, intrinsic :: iso_fortran_env, only: int64
  use, intrinsic :: ieee_arithmetic
  use, intrinsic :: ieee_exceptions
  implicit none
  private
  public :: load_svmlight_file,load_svmlight_files,dump_svmlight_file,svmlight_dataset,svmlight_labels
  type :: svmlight_labels
    real(dp), allocatable :: values(:)
  end type
  type :: svmlight_dataset
    type(csr_matrix) :: x
    real(dp), allocatable :: y(:)
    type(svmlight_labels), allocatable :: labels(:)
    integer(int64), allocatable :: query_id(:)
    logical :: multilabel=.false.
  end type
  type :: target_row
    real(dp) :: y=0
    real(dp), allocatable :: labels(:)
    integer :: pointer=1
    integer(int64) :: qid=0
    logical :: has_qid=.false.
  end type
  interface dump_svmlight_file
    module procedure dump_dense_vector,dump_sparse_vector,dump_dense_matrix,dump_sparse_matrix
  end interface
contains
  logical function whitespace(c)
    character, intent(in) :: c
    whitespace=c==' '.or.(iachar(c)>=9.and.iachar(c)<=13)
  end function
  function token(line,pos) result(value)
    character(*), intent(in) :: line
    integer, intent(inout) :: pos
    character(:), allocatable :: value
    integer :: first
    do while(pos<=len(line))
      if(.not.whitespace(line(pos:pos))) exit
      pos=pos+1
    end do
    first=pos
    do while(pos<=len(line))
      if(whitespace(line(pos:pos))) exit
      pos=pos+1
    end do
    value=line(first:pos-1)
  end function
  function lower(text) result(value)
    character(*), intent(in) :: text
    character(len(text)) :: value
    integer :: i,k
    value=text
    do i=1,len(text)
      k=iachar(text(i:i));if(k>=65.and.k<=90) value(i:i)=achar(k+32)
    end do
  end function
  integer(int64) function integer_value(text) result(value)
    character(*), intent(in) :: text
    character(:), allocatable :: clean
    integer :: i,start,ios
    start=1
    call require(len(text)>0,'SVMlight empty integer')
    if(text(1:1)=='+'.or.text(1:1)=='-') start=2
    call require(start<=len(text),'SVMlight invalid integer')
    clean=text(:start-1)
    do i=start,len(text)
      if(text(i:i)=='_') then
        call require(i>start.and.i<len(text),'SVMlight invalid integer underscore')
        call require(text(i-1:i-1)>='0'.and.text(i-1:i-1)<='9','SVMlight invalid integer underscore')
        call require(text(i+1:i+1)>='0'.and.text(i+1:i+1)<='9','SVMlight invalid integer underscore')
      else
        call require(text(i:i)>='0'.and.text(i:i)<='9','SVMlight invalid integer')
        clean=clean//text(i:i)
      end if
    end do
    read(clean,*,iostat=ios) value
    call require(ios==0,'SVMlight integer is out of range')
  end function
  subroutine sort_labels(values)
    real(dp), intent(inout) :: values(:)
    type(ieee_status_type) :: state
    real(dp) :: value
    integer :: run,i,j,lo,hi,mid,n,equal_tail
    n=size(values);if(n<2) return
    ! CPython 3.13.3 Objects/listobject.c count_run/binarysort (PSF license,
    ! LICENSES/cpython-LICENSE.txt). Its two-way less-than comparisons matter
    ! for NaNs, which compare neither less nor greater than a finite label.
    call ieee_get_status(state);call ieee_set_halting_mode(ieee_all,.false.)
    run=1
    do while(run<n)
      if(values(run+1)<values(run)) exit
      run=run+1
    end do
    if(run<n) then
      if(run>1) then
        if(values(1)<values(run)) then
          call binary_tail();call ieee_set_status(state);return
        end if
        values(:run)=values(run:1:-1)
      end if
      run=run+1;equal_tail=0
      do while(run<n)
        if(values(run+1)<values(run)) then
          if(equal_tail>0) values(run-equal_tail:run)=values(run:run-equal_tail:-1)
          equal_tail=0
        else if(values(run)<values(run+1)) then
          exit
        else
          equal_tail=equal_tail+1
        end if
        run=run+1
      end do
      if(equal_tail>0) values(run-equal_tail:run)=values(run:run-equal_tail:-1)
      values(:run)=values(run:1:-1)
      do while(run<n)
        if(values(run+1)<values(run)) exit
        run=run+1
      end do
    end if
    call binary_tail()
    call ieee_set_status(state)
  contains
    subroutine binary_tail()
    do i=run+1,n
      value=values(i);lo=1;hi=i
      do while(lo<hi)
        mid=lo+(hi-lo)/2
        if(value<values(mid)) then
          hi=mid
        else
          lo=mid+1
        end if
      end do
      do j=i,lo+1,-1
        values(j)=values(j-1)
      end do
      values(lo)=value
    end do
    end subroutine
  end subroutine
  real(dp) function real_value(text) result(value)
    character(*), intent(in) :: text
    character(:), allocatable :: clean,word
    type(ieee_status_type) :: state
    integer :: i,start,digits,ios
    logical :: exponent,dot
    word=lower(text);start=1
    call require(len(word)>0,'SVMlight empty real value')
    if(word(1:1)=='+'.or.word(1:1)=='-') start=2
    if(word(start:)=='nan') then
      value=ieee_value(0._dp,ieee_quiet_nan);return
    else if(word(start:)=='inf'.or.word(start:)=='infinity') then
      value=ieee_value(0._dp,ieee_positive_inf)
      if(word(1:1)=='-') value=-value
      return
    end if
    clean='';digits=0;exponent=.false.;dot=.false.
    do i=1,len(word)
      select case(word(i:i))
      case('0':'9');digits=digits+1;clean=clean//word(i:i)
      case('+','-')
        if(i/=1) then
          call require(i>1,'SVMlight invalid real value')
          call require(word(i-1:i-1)=='e','SVMlight invalid real sign')
        end if
        clean=clean//word(i:i)
      case('.')
        call require(.not.dot.and..not.exponent,'SVMlight invalid real decimal')
        dot=.true.;clean=clean//'.'
      case('e')
        call require(.not.exponent.and.digits>0,'SVMlight invalid real exponent')
        exponent=.true.;digits=0;clean=clean//'e'
      case('_')
        call require(i>1.and.i<len(word),'SVMlight invalid numeric underscore')
        call require(word(i-1:i-1)>='0'.and.word(i-1:i-1)<='9','SVMlight invalid numeric underscore')
        call require(word(i+1:i+1)>='0'.and.word(i+1:i+1)<='9','SVMlight invalid numeric underscore')
      case default
        call require(.false.,'SVMlight invalid real value')
      end select
    end do
    call require(digits>0,'SVMlight invalid real value')
    ! Parsing valid overflow/underflow literals must not alter caller IEEE state.
    call ieee_get_status(state);call ieee_set_halting_mode(ieee_all,.false.)
    read(clean,*,iostat=ios) value
    call ieee_set_status(state)
    call require(ios==0,'SVMlight real conversion failed')
  end function
  subroutine read_line(unit,position,bytes,line)
    integer, intent(in) :: unit
    integer(int64), intent(inout) :: position
    integer(int64), intent(in) :: bytes
    character(:), allocatable, intent(out) :: line
    character(4096) :: buffer
    integer :: take,k,ios
    line=''
    do while(position<=bytes)
      take=int(min(4096_int64,bytes-position+1))
      read(unit,pos=position,iostat=ios) buffer(:take)
      call require(ios==0,'SVMlight file read failed')
      k=index(buffer(:take),achar(10))
      if(k>0) then
        line=line//buffer(:k-1);position=position+k;return
      end if
      line=line//buffer(:take);position=position+take
    end do
  end subroutine
  integer function base_mode(zero_based) result(mode)
    class(*), optional, intent(in) :: zero_based
    mode=-1
    if(.not.present(zero_based)) return
    select type(zero_based)
    type is(logical);mode=merge(1,0,zero_based)
    type is(character(*))
      call require(zero_based=='auto','SVMlight zero_based must be logical or auto')
    class default
      call require(.false.,'SVMlight zero_based must be logical or auto')
    end select
  end function
  function load_svmlight_file(path,n_features,multilabel,zero_based,query_id,offset,length) result(dataset)
    character(*), intent(in) :: path
    integer, optional, intent(in) :: n_features
    logical, optional, intent(in) :: multilabel,query_id
    class(*), optional, intent(in) :: zero_based
    integer(int64), optional, intent(in) :: offset,length
    type(svmlight_dataset) :: dataset
    type(svmlight_dataset), allocatable :: datasets(:)
    datasets=load_svmlight_files([path],n_features,multilabel,zero_based,query_id,offset,length)
    dataset=datasets(1)
  end function
  function load_svmlight_files(paths,n_features,multilabel,zero_based,query_id,offset,length) result(datasets)
    character(*), intent(in) :: paths(:)
    integer, optional, intent(in) :: n_features
    logical, optional, intent(in) :: multilabel,query_id
    class(*), optional, intent(in) :: zero_based
    integer(int64), optional, intent(in) :: offset,length
    type(svmlight_dataset), allocatable :: datasets(:)
    integer(int64) :: skip,span
    integer :: mode,i,width
    logical :: multi,query,shift
    mode=base_mode(zero_based);skip=0;span=-1;multi=.false.;query=.false.
    if(present(offset)) skip=offset
    if(present(length)) span=length
    if(present(multilabel)) multi=multilabel
    if(present(query_id)) query=query_id
    call require(size(paths)>0,'SVMlight file list must be nonempty')
    call require(skip>=0,'SVMlight offset must be nonnegative')
    if(span>0) call require(skip<=huge(skip)-span,'SVMlight byte range overflows')
    if(skip/=0.or.span>0) then
      call require(present(n_features),'SVMlight n_features is required for byte ranges')
      if(mode==-1) mode=1
    end if
    if(present(n_features)) call require(n_features>=1,'SVMlight n_features must be positive')
    allocate(datasets(size(paths)));shift=mode==0
    if(mode==-1) shift=.true.
    do i=1,size(paths)
      datasets(i)=load_raw(paths(i),multi,query,mode,skip,span)
      if(mode==-1) then
        if(size(datasets(i)%x%indices)==0) then
          shift=.false.
        else if(minval(datasets(i)%x%indices)==0) then
          shift=.false.
        end if
      end if
    end do
    width=1
    do i=1,size(paths)
      if(.not.shift) datasets(i)%x%indices=datasets(i)%x%indices+1
      if(size(datasets(i)%x%indices)>0) width=max(width,maxval(datasets(i)%x%indices))
    end do
    if(present(n_features)) then
      call require(n_features>=width,'SVMlight n_features is smaller than file feature width')
      width=n_features
    end if
    do i=1,size(paths)
      datasets(i)%x%n_cols=width;call datasets(i)%x%validate()
    end do
  end function
  function load_raw(path,multi,query,mode,skip,span) result(dataset)
    character(*), intent(in) :: path
    logical, intent(in) :: multi,query
    integer, intent(in) :: mode
    integer(int64), intent(in) :: skip,span
    type(svmlight_dataset) :: dataset
    type(target_row), allocatable :: rows(:),grown_rows(:)
    real(dp), allocatable :: values(:),grown_values(:),labels(:)
    integer, allocatable :: columns(:),grown_columns(:),order(:)
    integer :: unit,ios,pos,hash,n,used,i,colon,previous,first,last,k,nq
    integer(int64) :: bytes,position,idx
    character(:), allocatable :: line,word,label
    logical :: feature_first
    open(newunit=unit,file=path,status='old',access='stream',form='unformatted',action='read',iostat=ios)
    call require(ios==0,'SVMlight cannot open input file')
    inquire(unit=unit,size=bytes);position=min(skip,bytes)+1
    if(skip>0) call read_line(unit,position,bytes,line)
    allocate(rows(128),values(512),columns(512));n=0;used=0
    do while(position<=bytes)
      call read_line(unit,position,bytes,line)
      hash=index(line,'#');if(hash>0) line=line(:hash-1)
      pos=1;word=token(line,pos);if(len(word)==0) cycle
      if(n==size(rows)) then
        call require(n<huge(1)/2,'SVMlight too many rows')
        allocate(grown_rows(2*n));grown_rows(:n)=rows;call move_alloc(grown_rows,rows)
      end if
      n=n+1;rows(n)%pointer=used+1
      feature_first=multi.and.index(word,':')>0
      if(multi) then
        if(feature_first) then
          allocate(rows(n)%labels(0))
        else
          k=1
          do i=1,len(word)
            if(word(i:i)==',') k=k+1
          end do
          allocate(labels(k));first=1
          do i=1,k
            last=index(word(first:),',')
            if(last==0) last=len(word)-first+2
            label=word(first:first+last-2);labels(i)=real_value(label);first=first+last
          end do
          ! Python sorts tuples but retains duplicate labels.
          call sort_labels(labels);rows(n)%labels=labels;deallocate(labels)
        end if
      else
        rows(n)%y=real_value(word)
      end if
      if(.not.feature_first) word=token(line,pos)
      if(len(word)>=3) then
        if(word(:3)=='qid') then
          colon=index(word,':');call require(colon>0,'SVMlight invalid qid token')
          if(query) then
            rows(n)%qid=integer_value(word(colon+1:));rows(n)%has_qid=.true.
          end if
          word=token(line,pos)
        end if
      end if
      previous=-1
      do while(len(word)>0)
        colon=index(word,':')
        call require(colon>1.and.colon<len(word),'SVMlight invalid feature token')
        idx=integer_value(word(:colon-1))
        call require(idx>=0.and.idx<int(huge(1),int64),'SVMlight feature index is out of range')
        if(mode==0) call require(idx/=0,'SVMlight one-based feature index must be positive')
        call require(idx>previous,'SVMlight feature indices must be sorted and unique')
        if(used==size(values)) then
          call require(used<huge(1)/2,'SVMlight too many stored values')
          allocate(grown_values(2*used),grown_columns(2*used));grown_values(:used)=values;grown_columns(:used)=columns
          call move_alloc(grown_values,values);call move_alloc(grown_columns,columns)
        end if
        used=used+1;columns(used)=int(idx);values(used)=real_value(word(colon+1:));previous=int(idx)
        word=token(line,pos)
      end do
      if(span>0) then
        if(position-1>skip+span) exit
      end if
    end do
    close(unit);dataset%multilabel=multi
    dataset%x%n_rows=n;dataset%x%indices=columns(:used);dataset%x%data=values(:used)
    allocate(dataset%x%indptr(n+1));dataset%x%indptr(n+1)=used+1
    nq=count(rows(:n)%has_qid);allocate(dataset%query_id(nq));nq=0
    if(multi) then
      allocate(dataset%labels(n),dataset%y(0))
    else
      allocate(dataset%labels(0),dataset%y(n))
    end if
    do i=1,n
      dataset%x%indptr(i)=rows(i)%pointer
      if(multi) then
        call move_alloc(rows(i)%labels,dataset%labels(i)%values)
      else
        dataset%y(i)=rows(i)%y
      end if
      if(rows(i)%has_qid) then
        nq=nq+1;dataset%query_id(nq)=rows(i)%qid
      end if
    end do
  end function
  function number(value) result(text)
    real(dp), intent(in) :: value
    character(:), allocatable :: text
    character(32) :: buffer
    write(buffer,'(es24.15e3)') value;text=trim(adjustl(buffer))
  end function
  function int_text(value) result(text)
    integer(int64), intent(in) :: value
    character(:), allocatable :: text
    character(32) :: buffer
    write(buffer,'(i0)') value;text=trim(buffer)
  end function
  subroutine dump_dense_vector(x,y,path,zero_based,comment,query_id,multilabel)
    real(dp), intent(in) :: x(:,:),y(:)
    character(*), intent(in) :: path
    logical, optional, intent(in) :: zero_based,multilabel
    character(*), optional, intent(in) :: comment
    class(*), optional, intent(in) :: query_id(:)
    type(csr_matrix) :: sparse
    sparse=csr_from_dense(x)
    call dump_sparse_vector(sparse,y,path,zero_based,comment,query_id,multilabel)
  end subroutine
  subroutine dump_sparse_vector(x,y,path,zero_based,comment,query_id,multilabel)
    type(csr_matrix), intent(in) :: x
    real(dp), intent(in) :: y(:)
    character(*), intent(in) :: path
    logical, optional, intent(in) :: zero_based,multilabel
    character(*), optional, intent(in) :: comment
    class(*), optional, intent(in) :: query_id(:)
    if(present(multilabel)) call require(.not.multilabel,'SVMlight multilabel dump requires an indicator matrix')
    call dump_body(x,reshape(y,[size(y),1]),path,.false.,zero_based,comment,query_id)
  end subroutine
  subroutine dump_dense_matrix(x,y,path,zero_based,comment,query_id,multilabel)
    real(dp), intent(in) :: x(:,:),y(:,:)
    character(*), intent(in) :: path
    logical, optional, intent(in) :: zero_based,multilabel
    character(*), optional, intent(in) :: comment
    class(*), optional, intent(in) :: query_id(:)
    type(csr_matrix) :: sparse
    sparse=csr_from_dense(x)
    call dump_sparse_matrix(sparse,y,path,zero_based,comment,query_id,multilabel)
  end subroutine
  subroutine dump_sparse_matrix(x,y,path,zero_based,comment,query_id,multilabel)
    type(csr_matrix), intent(in) :: x
    real(dp), intent(in) :: y(:,:)
    character(*), intent(in) :: path
    logical, optional, intent(in) :: zero_based,multilabel
    character(*), optional, intent(in) :: comment
    class(*), optional, intent(in) :: query_id(:)
    logical :: multi
    multi=.false.;if(present(multilabel)) multi=multilabel
    call require(multi.or.size(y,2)==1,'SVMlight ordinary matrix target must have one column')
    call dump_body(x,y,path,multi,zero_based,comment,query_id)
  end subroutine
  subroutine dump_body(x,y,path,multi,zero_based,comment,query_id)
    type(csr_matrix), intent(in) :: x
    real(dp), intent(in) :: y(:,:)
    character(*), intent(in) :: path
    logical, intent(in) :: multi
    logical, optional, intent(in) :: zero_based
    character(*), optional, intent(in) :: comment
    class(*), optional, intent(in) :: query_id(:)
    integer(int64), allocatable :: qids(:)
    integer, allocatable :: order(:)
    integer :: i,j,k,lo,hi,unit,ios,base,first,last
    character(:), allocatable :: line,labels
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'SVMlight dump features must be nonempty')
    call require(size(y,1)==x%n_rows.and.size(y,2)>0,'SVMlight dump target shape mismatch')
    call require(all(ieee_is_finite(x%data)).and.all(ieee_is_finite(y)),'SVMlight dump values must be finite')
    base=0;if(present(zero_based)) base=merge(0,1,zero_based)
    allocate(qids(0))
    if(present(query_id)) then
      call require(size(query_id)==x%n_rows,'SVMlight dump query_id length mismatch')
      select type(query_id)
      type is(integer);qids=int(query_id,int64)
      type is(integer(int64));qids=query_id
      class default;call require(.false.,'SVMlight dump query_id must be integer')
      end select
    end if
    if(present(comment)) call require(index(comment,achar(0))==0,'SVMlight comment contains NUL')
    open(newunit=unit,file=path,status='replace',action='write',iostat=ios)
    call require(ios==0,'SVMlight cannot open output file')
    if(present(comment)) then
      if(len(comment)>0) then
        write(unit,'(a)') '# Generated by dump_svmlight_file from fscikit-learn'
        write(unit,'(a)') '# Column indices are '//int_text(int(base,int64))//'-based'
        write(unit,'(a)') '#'
        first=1
        do while(first<=len(comment))
          last=index(comment(first:),achar(10));if(last==0) last=len(comment)-first+2
          line=comment(first:first+last-2)
          if(len(line)>0) then
            if(line(len(line):)==achar(13)) line=line(:len(line)-1)
          end if
          write(unit,'(a)') '# '//line;first=first+last
        end do
      end if
    end if
    do i=1,x%n_rows
      labels=''
      if(multi) then
        do j=1,size(y,2)
          if(y(i,j)==0) cycle
          if(len(labels)>0) labels=labels//','
          labels=labels//int_text(int(j-1,int64))
        end do
      else
        labels=number(y(i,1))
      end if
      line=labels
      if(size(qids)>0) line=line//' qid:'//int_text(qids(i))
      lo=x%indptr(i);hi=x%indptr(i+1)-1
      order=argsort(real(x%indices(lo:hi),dp))
      do j=1,size(order)
        k=lo+order(j)-1
        line=line//' '//int_text(int(x%indices(k)-1+base,int64))//':'//number(x%data(k))
      end do
      write(unit,'(a)',iostat=ios) line
      call require(ios==0,'SVMlight output write failed')
    end do
    close(unit,iostat=ios);call require(ios==0,'SVMlight output close failed')
  end subroutine
end module
