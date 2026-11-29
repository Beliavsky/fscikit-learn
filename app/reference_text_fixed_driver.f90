program reference_text_fixed_driver
  use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_vectorizer
  use sklearn_feature_extraction,only:feature_string,feature_row
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp
  implicit none
  class(count_vectorizer),allocatable::model
  type(feature_string),allocatable::terms(:),docs(:),query(:),names(:)
  type(csr_matrix)::matrix,raw
  type(feature_row),allocatable::rows(:)
  real(dp),allocatable::dense(:,:),data(:)
  character(:),allocatable::chars(:)
  integer,allocatable::indices(:),ptr(:),cols(:)
  integer::n,m,kind,analysis,lo,hi,lower,binary,nv,mapped,mode,norm,idf,smooth,stop,learned,i,rn,rp,nnz
  character(8),parameter::analyzers(3)=[character(8)::'word','char','char_wb'],norms(3)=[character(8)::'none','l1','l2']
  read(*,*)n,m,kind,analysis,lo,hi,lower,binary,nv,mapped,mode,norm,idf,smooth,stop,learned
  if(kind==0)then
    allocate(count_vectorizer::model)
  else
    allocate(tfidf_vectorizer::model)
  end if
  model%analyzer=analyzers(analysis+1);model%ngram_min=lo;model%ngram_max=hi
  model%lowercase=lower/=0;model%binary=binary/=0
  if(stop==1)model%english_stop_words=.true.
  if(stop==2)model%stop_words=[character(3)::'red']
  select type(model)
  type is(tfidf_vectorizer)
    model%tfidf%norm=norms(norm+1);model%tfidf%use_idf=idf/=0;model%tfidf%smooth_idf=smooth/=0
  end select
  allocate(terms(nv),docs(n),query(m),indices(nv))
  do i=1,nv;call read_text(terms(i));end do
  if(mapped/=0)read(*,*)indices
  do i=1,n;call read_text(docs(i));end do
  do i=1,m;call read_text(query(i));end do
  read(*,*)rn,rp,nnz;allocate(ptr(rn+1),cols(nnz),data(nnz));read(*,*)ptr;read(*,*)cols;read(*,*)data
  raw=csr_from_arrays(rn,rp,ptr,cols,data)
  if(learned==0)then
    if(mode==0)then
      if(mapped==0)then
        call model%set_vocabulary(terms)
      else
        call model%set_vocabulary(terms,indices)
      end if
    else
      chars=characters(terms)
      if(mapped==0)then
        call model%set_vocabulary(chars)
      else
        call model%set_vocabulary(chars,indices)
      end if
    end if
    ! Valid individual controls whose relation and pruning must be ignored.
    model%min_df=10;model%max_df_count=1;model%max_features=1
    names=model%get_feature_strings_out();call print_names('prefit_names',names)
    if(kind==0)then
      if(mode==0)then
        matrix=model%transform_csr(query)
      else
        chars=characters(query);matrix=model%transform_csr(chars)
      end if
      call print_csr('prefit_query',matrix)
    end if
  end if
  if(mode==0)then
    matrix=model%fit_transform_csr(docs)
  else
    chars=characters(docs);matrix=model%fit_transform_csr(chars)
  end if
  call print_csr('fit',matrix);names=model%get_feature_strings_out();call print_names('names',names)
  print *,'fixed',merge(1,0,model%fixed_vocabulary_)
  if(mode==0)then
    matrix=model%transform_csr(query);dense=model%transform(query)
  else
    chars=characters(query);matrix=model%transform_csr(chars);dense=model%transform(chars)
  end if
  call print_csr('query',matrix);call print_dense('dense_query',dense)
  rows=model%inverse_transform(matrix);call print_rows('inverse_query',rows)
  rows=model%inverse_transform(dense);call print_rows('inverse_dense_query',rows)
  rows=model%inverse_transform(raw);call print_rows('inverse_raw',rows)
  rows=model%inverse_transform(raw%to_dense());call print_rows('inverse_raw_dense',rows)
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
  call model%clear_vocabulary();model%min_df=1;model%max_df_count=-1;model%max_features=0
  call model%fit([character(32)::'fresh learned red fox','new blue fox'])
  names=model%get_feature_strings_out();call print_names('cleared_names',names)
  print *,'cleared_fixed',merge(1,0,model%fixed_vocabulary_)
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
  subroutine print_names(name,values)
    character(*),intent(in)::name
    type(feature_string),intent(in)::values(:)
    integer::j
    print *,name,size(values)
    do j=1,size(values);call print_text(values(j)%text);end do
  end subroutine
  subroutine print_rows(name,values)
    character(*),intent(in)::name
    type(feature_row),intent(in)::values(:)
    integer::j,k
    print *,name,size(values)
    do j=1,size(values)
      print *,size(values(j)%tokens)
      do k=1,size(values(j)%tokens);call print_text(values(j)%tokens(k)%text);end do
    end do
  end subroutine
end program
