program reference_text_csr_driver
  use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_vectorizer
  use sklearn_feature_extraction,only:feature_string
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp
  implicit none
  class(count_vectorizer),allocatable::model
  type(feature_string),allocatable::train(:),query(:),names(:)
  character(:),allocatable::chars(:)
  type(csr_matrix)::matrix
  real(dp),allocatable::dense(:,:)
  integer::n,m,kind,analysis,lo,hi,token,lower,binary,english,nstop,minmode,maxmode,limit,norm,idf,smooth,sublinear,mode,i
  real(dp)::mindf,maxdf
  character(8),parameter::analyzers(3)=[character(8)::'word','char','char_wb'],norms(3)=[character(8)::'none','l1','l2']
  character(16)::argument
  read(*,*)n,m,kind,analysis,lo,hi,token,lower,binary,english,nstop,minmode,mindf,maxmode,maxdf,limit, &
    norm,idf,smooth,sublinear,mode
  if(kind==0)then
    allocate(count_vectorizer::model)
  else
    allocate(tfidf_vectorizer::model)
  end if
  call get_command_argument(1,argument)
  if(trim(argument)=='accent_ascii'.or.trim(argument)=='accent_unicode')model%strip_accents=argument(8:)
  model%analyzer=analyzers(analysis+1);model%ngram_min=lo;model%ngram_max=hi;model%token_min_length=token
  model%lowercase=lower/=0;model%binary=binary/=0;model%english_stop_words=english/=0;model%max_features=limit
  if(minmode==0)then
    model%min_df=int(mindf)
  else
    model%min_df_fraction=mindf
  end if
  if(maxmode==0)then
    model%max_df=maxdf
  else
    model%max_df_count=int(maxdf)
  end if
  allocate(train(n),query(m))
  if(nstop>0)then
    block
      type(feature_string),allocatable::stops(:)
      allocate(stops(nstop));do i=1,nstop;call read_text(stops(i));end do
      chars=characters(stops);model%stop_words=chars;deallocate(chars)
    end block
  end if
  do i=1,n;call read_text(train(i));end do
  do i=1,m;call read_text(query(i));end do
  select type(model)
  type is(tfidf_vectorizer)
    model%tfidf%norm=norms(norm+1);model%tfidf%use_idf=idf/=0;model%tfidf%smooth_idf=smooth/=0
    model%tfidf%sublinear_tf=sublinear/=0
  end select
  if(mode==0)then
    matrix=model%fit_transform_csr(train)
  else
    chars=characters(train);matrix=model%fit_transform_csr(chars)
  end if
  names=model%get_feature_strings_out();print *,'names',size(names)
  do i=1,size(names);call print_text(names(i)%text);end do
  call print_csr('fit_csr',matrix)
  if(mode==0)then
    dense=model%fit_transform(train);call print_dense('fit_dense',dense)
    matrix=model%transform_csr(query);call print_csr('query_csr',matrix)
    dense=model%transform(query);call print_dense('query_dense',dense)
    call model%fit(train);matrix=model%transform_csr(query)
  else
    chars=characters(train);dense=model%fit_transform(chars);call print_dense('fit_dense',dense)
    chars=characters(query);matrix=model%transform_csr(chars);call print_csr('query_csr',matrix)
    dense=model%transform(chars);call print_dense('query_dense',dense)
    chars=characters(train);call model%fit(chars);chars=characters(query);matrix=model%transform_csr(chars)
  end if
  call print_csr('refit_query',matrix)
  select type(model)
  type is(tfidf_vectorizer)
    if(allocated(model%tfidf%idf_))then
      call print_dense('idf',reshape(model%tfidf%idf_,[1,size(model%tfidf%idf_)]))
    else
      call print_dense('idf',reshape([real(dp)::],[1,0]))
    end if
  class default
    call print_dense('idf',reshape([real(dp)::],[1,0]))
  end select
contains
  function characters(values)result(out)
    type(feature_string),intent(in)::values(:)
    character(:),allocatable::out(:)
    integer::j,width
    width=0;do j=1,size(values);width=max(width,len(values(j)%text));end do
    allocate(character(width)::out(size(values)))
    do j=1,size(values);out(j)=values(j)%text;end do
  end function
  subroutine read_text(value)
    type(feature_string),intent(out)::value
    character(:),allocatable::hex
    integer::length,j,code
    read(*,*)length;allocate(character(2*length)::hex);read(*,'(A)')hex
    allocate(character(length)::value%text)
    do j=1,length;read(hex(2*j-1:2*j),'(Z2)')code;value%text(j:j)=achar(code);end do
  end subroutine
  subroutine print_text(value)
    character(*),intent(in)::value
    integer::j
    print *,len(value)
    do j=1,len(value);write(*,'(Z2.2)',advance='no')iachar(value(j:j));end do
    print *
  end subroutine
  subroutine print_csr(name,x)
    character(*),intent(in)::name
    type(csr_matrix),intent(in)::x
    print *,name,x%n_rows,x%n_cols,x%nnz()
    print *,x%indptr-1;print *,x%indices-1;write(*,'(*(ES26.17E3,1X))')x%data
  end subroutine
  subroutine print_dense(name,x)
    character(*),intent(in)::name
    real(dp),intent(in)::x(:,:)
    print *,name,shape(x)
    write(*,'(*(ES26.17E3,1X))')reshape(x,[size(x)])
  end subroutine
end program
