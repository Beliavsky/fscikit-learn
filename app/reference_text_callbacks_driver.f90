program reference_text_callbacks_driver
 use sklearn_common,only:dp
 use sklearn_hashing_text,only:hashing_vectorizer
 use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_vectorizer
 use sklearn_feature_extraction,only:feature_string
 use sklearn_sparse,only:csr_matrix
 implicit none
 type(hashing_vectorizer)::h
 type(count_vectorizer)::c
 type(tfidf_vectorizer)::t
 type(feature_string),allocatable::docs(:),tokens(:),names(:)
 type(csr_matrix)::matrix
 real(dp),allocatable::idf(:)
 integer::u,v,ncases,id,n,family,kind,pre,tok,lower,accent,stops,gmin,gmax,norm,binary,maximum,i,j
 character(8),parameter::analyzers(4)=[character(8)::'word','char','char_wb','callable']
 character(8),parameter::accents(4)=[character(8)::'none','ascii','unicode','callable']
 character(4),parameter::norms(3)=[character(4)::'none','l1','l2']
 character(512)::input_path,output_path
 call get_command_argument(1,input_path);call get_command_argument(2,output_path)
 open(newunit=u,file=trim(input_path),status='old');open(newunit=v,file=trim(output_path),status='replace')
 read(u,*)ncases
 do id=1,ncases
  read(u,*)n,family,kind,pre,tok,lower,accent,stops,gmin,gmax,norm,binary,maximum
  allocate(docs(n))
  do i=1,n;call read_text(docs(i));end do
  h=hashing_vectorizer();h%n_features=31;h%analyzer=analyzers(kind+1);h%strip_accents=accents(accent+1)
  h%lowercase=lower==1;h%ngram_min=gmin;h%ngram_max=gmax;h%norm=norms(norm+1);h%binary=binary==1
  if(pre==1)h%preprocessor=>prepare
  if(accent==3)h%accent_function=>accent_prepare
  if(tok==1)then
   h%tokenizer=>split_pipe;h%token_min_length=999
  end if
  if(kind==3)h%analyzer_function=>raw_analyzer
  if(stops==1)h%stop_words=[character(4)::'stop','b']
  if(stops==2)h%english_stop_words=.true.
  c=count_vectorizer();c%analyzer=h%analyzer;c%strip_accents=h%strip_accents;c%lowercase=h%lowercase
  c%ngram_min=gmin;c%ngram_max=gmax;c%binary=h%binary;c%max_features=maximum;c%token_min_length=h%token_min_length
  c%preprocessor=>h%preprocessor;c%tokenizer=>h%tokenizer;c%analyzer_function=>h%analyzer_function
  c%accent_function=>h%accent_function
  if(allocated(h%stop_words))c%stop_words=h%stop_words
  c%english_stop_words=h%english_stop_words
  names=[feature_string::];idf=[real(dp)::]
  select case(family)
  case(0);matrix=h%fit_transform(docs)
  case(1);matrix=c%fit_transform_csr(docs);names=c%get_feature_strings_out()
  case(2)
   t=tfidf_vectorizer();t%count_vectorizer=c;t%tfidf%norm=norms(norm+1)
   matrix=t%fit_transform_csr(docs);names=t%get_feature_strings_out();idf=t%tfidf%idf_
  end select
  write(v,*)id,matrix%n_rows,matrix%n_cols,matrix%nnz(),size(names),size(idf)
  write(v,*)matrix%indptr;write(v,*)matrix%indices;write(v,*)matrix%data;write(v,*)idf
  do i=1,size(names);call write_text(names(i)%text);end do
  do i=1,n
   tokens=h%analyze(docs(i)%text);write(v,*)size(tokens)
   do j=1,size(tokens);call write_text(tokens(j)%text);end do
  end do
  deallocate(docs,names,idf)
 end do
 close(u);close(v)
contains
 subroutine read_text(value)
  type(feature_string),intent(out)::value
  integer::length,i
  integer,allocatable::codes(:)
  read(u,*)length;allocate(character(length)::value%text);allocate(codes(length))
  if(length>0)read(u,*)codes
  do i=1,length;value%text(i:i)=achar(codes(i));end do
 end subroutine
 subroutine write_text(value)
  character(*),intent(in)::value
  integer::i
  write(v,*)len(value)
  if(len(value)>0)write(v,*)[(iachar(value(i:i)),i=1,len(value))]
 end subroutine
 function prepare(document)result(value)
  character(*),intent(in)::document
  character(:),allocatable::value
  value='Prefix|'//document
 end function
 function accent_prepare(document)result(value)
  character(*),intent(in)::document
  character(:),allocatable::value
  value='ACC|'//document
 end function
 function split_pipe(document)result(values)
  character(*),intent(in)::document
  type(feature_string),allocatable::values(:)
  integer::i,j,start,count_
  count_=1
  do i=1,len(document)
   if(document(i:i)=='|')count_=count_+1
  end do
  allocate(values(count_));start=1;j=1
  do i=1,len(document)
   if(document(i:i)/='|')cycle
   values(j)%text=document(start:i-1);j=j+1;start=i+1
  end do
  values(j)%text=document(start:)
 end function
 function raw_analyzer(document)result(values)
  character(*),intent(in)::document
  type(feature_string),allocatable::values(:)
  allocate(values(3));values(1)%text=document;values(2)%text='';values(3)%text='RAW'
 end function
end program
