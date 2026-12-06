program test_text_callbacks
 use sklearn,only:dp,hashing_vectorizer,count_vectorizer,tfidf_vectorizer,feature_string,csr_matrix
 use sklearn_common,only:require
 implicit none
 type(hashing_vectorizer)::h
 type(count_vectorizer)::c,copy
 type(tfidf_vectorizer)::t
 type(feature_string)::docs(2)
 type(feature_string),allocatable::tokens(:),names(:)
 type(csr_matrix)::matrix
 integer::calls
 character(32)::mode
 docs(1)%text='UPPER|a';docs(2)%text='lower|B';calls=0
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('analyzer_unset');h%analyzer='callable';tokens=h%analyze('text')
 case('accent_unset');h%strip_accents='callable';tokens=h%analyze('text')
 case('token_unallocated');h%tokenizer=>bad_tokens;tokens=h%analyze('text')
 case('analyzer_unallocated');h%analyzer='callable';h%analyzer_function=>bad_tokens;tokens=h%analyze('text')
 case('preprocess_utf8');h%preprocessor=>bad_utf8;tokens=h%analyze('text')
 case('accent_utf8');h%strip_accents='callable';h%accent_function=>bad_utf8;tokens=h%analyze('text')
 case('token_utf8');h%tokenizer=>bad_utf8_tokens;tokens=h%analyze('text')
 case('count_unset');c%analyzer='callable';matrix=c%fit_transform_csr(docs)
 end select
 h%tokenizer=>split_pipe;h%token_min_length=999;h%stop_words=[character(4)::'b','stop'];h%ngram_max=2
 tokens=h%analyze('AA|b |stop|C')
 call require(size(tokens)==5.and.tokens(1)%text=='aa'.and.len(tokens(2)%text)==2,'custom tokenizer bypasses pattern but keeps lowercasing')
 call require(tokens(2)%text=='b '.and.len(tokens(4)%text)==5,'stop words do not consume significant token trailing spaces')
 h%preprocessor=>prefix;tokens=h%analyze('AA|b |stop|C')
 call require(size(tokens)==7.and.tokens(1)%text=='Prefix'.and.tokens(2)%text=='AA','preprocessor replaces built-in lowercase')
 nullify(h%preprocessor);h%strip_accents='callable';h%accent_function=>accent_prefix;tokens=h%analyze('AA|b')
 call require(size(tokens)==3.and.tokens(1)%text=='ACC'.and.tokens(2)%text=='aa','accent callback follows lowercase')
 h%analyzer='char';h%tokenizer=>bomb_tokens;h%preprocessor=>prefix;h%accent_function=>bomb
 tokens=h%analyze('AA')
 call require(size(tokens)>0,'character analyzer ignores tokenizer and custom preprocessor bypasses accent callback')
 h%analyzer='callable';h%analyzer_function=>raw;h%preprocessor=>bomb;h%tokenizer=>bomb_tokens
 h%ngram_min=2;h%ngram_max=3;h%stop_words=[character(3)::'RAW']
 tokens=h%analyze('UPPER|a')
 call require(size(tokens)==3.and.tokens(1)%text=='UPPER|a'.and.len(tokens(2)%text)==0.and.tokens(3)%text=='RAW','analyzer callback bypasses preprocessing/tokenization/ngrams/stop words')
 c%analyzer='callable';c%analyzer_function=>raw;c%preprocessor=>bomb;c%tokenizer=>bomb_tokens
 matrix=c%fit_transform_csr(docs);names=c%get_feature_strings_out()
 call require(matrix%n_cols==4.and.len(names(1)%text)==0.and.names(2)%text=='RAW','callback count vocabulary includes empty and case-sensitive tokens')
 tokens=c%analyze('query');call require(size(tokens)==3.and.tokens(1)%text=='query','CountVectorizer analyzer helper')
 copy=c;nullify(c%analyzer_function);tokens=copy%analyze('retained')
 call require(tokens(1)%text=='retained','assignment preserves callback association')
 call copy%set_vocabulary([character(3)::'','RAW']);matrix=copy%transform_csr(docs)
 call require(matrix%n_cols==2.and.size(matrix%data)==4.and.all(matrix%data==1),'fixed vocabulary uses callback features')
 t%count_vectorizer=copy;t%tfidf%norm='none';matrix=t%fit_transform_csr(docs)
 call require(all(matrix%data==1).and.all(t%tfidf%idf_==1),'TF-IDF inherited callback and fixed vocabulary')
 tokens=t%analyze('TFIDF');call require(tokens(1)%text=='TFIDF','TF-IDF analyzer helper')
 h%n_features=1000000000;matrix=h%transform(docs)
 call require(matrix%n_cols==1000000000.and.size(matrix%data)<=6,'callback hashing never allocates a feature-width dense array')
 call require(calls>0,'callbacks invoked')
 print *,'Text callback pipelines, bypass rules, whitespace, cloning and wide hashing: PASS'
contains
 function prefix(document)result(text)
  character(*),intent(in)::document
  character(:),allocatable::text
  text='Prefix|'//document
 end function
 function accent_prefix(document)result(text)
  character(*),intent(in)::document
  character(:),allocatable::text
  text='ACC|'//document
 end function
 function split_pipe(document)result(values)
  character(*),intent(in)::document
  type(feature_string),allocatable::values(:)
  integer::i,j,start,n
  n=1
  do i=1,len(document)
   if(document(i:i)=='|')n=n+1
  end do
  allocate(values(n));j=1;start=1
  do i=1,len(document)
   if(document(i:i)/='|')cycle
   values(j)%text=document(start:i-1);j=j+1;start=i+1
  end do
  values(j)%text=document(start:)
 end function
 function raw(document)result(values)
  character(*),intent(in)::document
  type(feature_string),allocatable::values(:)
  calls=calls+1;allocate(values(3));values(1)%text=document;values(2)%text='';values(3)%text='RAW'
 end function
 function bomb(document)result(text)
  character(*),intent(in)::document
  character(:),allocatable::text
  error stop 'bypassed text callback was invoked'
 end function
 function bomb_tokens(document)result(values)
  character(*),intent(in)::document
  type(feature_string),allocatable::values(:)
  error stop 'bypassed tokenizer was invoked'
 end function
 function bad_tokens(document)result(values)
  character(*),intent(in)::document
  type(feature_string),allocatable::values(:)
  allocate(values(1))
 end function
 function bad_utf8(document)result(text)
  character(*),intent(in)::document
  character(:),allocatable::text
  text=achar(233)
 end function
 function bad_utf8_tokens(document)result(values)
  character(*),intent(in)::document
  type(feature_string),allocatable::values(:)
  allocate(values(1));values(1)%text=achar(233)
 end function
end program
