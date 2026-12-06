! Count/TF-IDF contracts: sklearn 1.6.1 feature_extraction/text.py (BSD-3-Clause).
! Existing HashingVectorizer analyzers/stop words and NumPy ordering are reused.
! Native typed input/storage adapters are MIT contributions; see notices.
module sklearn_feature_extraction_text
  use sklearn_hashing_text,only:hashing_vectorizer,vectorizer_preprocessor,vectorizer_tokenizer
  use sklearn_text_accents,only:strip_accents_unicode,strip_accents_ascii
  use sklearn_feature_extraction,only:feature_string,feature_row
  use sklearn_label_encoding,only:string_label_encoder
  use sklearn_numpy_ordering,only:numpy_argsort
  use sklearn_common,only:dp,require,check_x
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_ieee_math,only:ieee_product,ieee_difference,ieee_quotient
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_value,ieee_quiet_nan,ieee_negative_inf
  implicit none
  private
  public::count_vectorizer,tfidf_transformer,tfidf_vectorizer,hashing_vectorizer
  public::strip_accents_unicode,strip_accents_ascii
  type::count_vectorizer
    logical::lowercase=.true.,binary=.false.,english_stop_words=.false.
    integer::min_df=1,max_features=0,max_df_count=-1,ngram_min=1,ngram_max=1,token_min_length=2
    real(dp)::max_df=1,min_df_fraction=-1
    character(8)::analyzer='word',strip_accents='none'
    character(:),allocatable::stop_words(:),vocabulary_(:)
    type(feature_string),allocatable::feature_strings_(:)
    logical::fixed_vocabulary_=.false.
    type(feature_string),allocatable::lookup_terms_(:)
    integer,allocatable::lookup_ids_(:)
    procedure(vectorizer_preprocessor),pointer,nopass::preprocessor=>null(),accent_function=>null()
    procedure(vectorizer_tokenizer),pointer,nopass::tokenizer=>null(),analyzer_function=>null()
  contains
    procedure,private::fit_chars=>count_fit_chars,fit_strings=>count_fit_strings
    procedure,private::transform_chars=>count_transform_chars,transform_strings=>count_transform_strings
    procedure,private::csr_chars=>count_csr_chars,csr_strings=>count_csr_strings
    procedure,private::fit_transform_chars=>count_fit_transform_chars,fit_transform_strings=>count_fit_transform_strings
    procedure,private::fit_csr_chars=>count_fit_csr_chars,fit_csr_strings=>count_fit_csr_strings
    generic::fit=>fit_chars,fit_strings
    generic::transform=>transform_chars,transform_strings
    generic::transform_csr=>csr_chars,csr_strings
    generic::fit_transform=>fit_transform_chars,fit_transform_strings
    generic::fit_transform_csr=>fit_csr_chars,fit_csr_strings
    procedure::get_feature_names_out=>feature_names
    procedure::get_feature_strings_out=>feature_strings
    procedure,private::set_vocab_chars,set_vocab_strings,inverse_dense,inverse_sparse
    generic::set_vocabulary=>set_vocab_chars,set_vocab_strings
    generic::inverse_transform=>inverse_dense,inverse_sparse
    procedure::clear_vocabulary
    procedure::analyze=>count_analyze
  end type
  type::tfidf_transformer
    logical::use_idf=.true.,smooth_idf=.true.,sublinear_tf=.false.
    character(8)::norm='l2'
    real(dp),allocatable::idf_(:)
    integer::n_features_in_=-1
  contains
    procedure,private::fit_dense=>tfidf_fit_dense,fit_sparse=>tfidf_fit_sparse
    procedure,private::transform_dense=>tfidf_transform_dense,transform_sparse=>tfidf_transform_sparse
    procedure,private::fit_transform_dense=>tfidf_fit_transform_dense,fit_transform_sparse=>tfidf_fit_transform_sparse
    generic::fit=>fit_dense,fit_sparse
    generic::transform=>transform_dense,transform_sparse
    generic::fit_transform=>fit_transform_dense,fit_transform_sparse
  end type
  type,extends(count_vectorizer)::tfidf_vectorizer
    type(tfidf_transformer)::tfidf
  contains
    procedure,private::fit_strings=>tfidf_vector_fit
    procedure,private::csr_strings=>tfidf_vector_transform
    procedure,private::fit_csr_strings=>tfidf_vector_fit_transform
  end type
contains
  function strings(documents)result(out)
    character(*),intent(in)::documents(:)
    type(feature_string),allocatable::out(:)
    integer::i
    allocate(out(size(documents)))
    do i=1,size(documents);out(i)%text=trim(documents(i));end do
  end function
  function analyzer_for(self)result(analyzer)
    class(count_vectorizer),intent(in)::self
    type(hashing_vectorizer)::analyzer
    analyzer%lowercase=self%lowercase;analyzer%analyzer=self%analyzer
    analyzer%strip_accents=self%strip_accents
    analyzer%ngram_min=self%ngram_min;analyzer%ngram_max=self%ngram_max
    analyzer%token_min_length=self%token_min_length;analyzer%english_stop_words=self%english_stop_words
    analyzer%preprocessor=>self%preprocessor;analyzer%tokenizer=>self%tokenizer
    analyzer%accent_function=>self%accent_function
    analyzer%analyzer_function=>self%analyzer_function
    if(allocated(self%stop_words))analyzer%stop_words=self%stop_words
    call analyzer%fit()
  end function
  function count_analyze(self,document)result(tokens)
    class(count_vectorizer),intent(in)::self
    character(*),intent(in)::document
    type(feature_string),allocatable::tokens(:)
    type(hashing_vectorizer)::analyzer
    analyzer=analyzer_for(self);tokens=analyzer%analyze(document)
  end function
  subroutine thresholds(self,n,low,high,check_relation)
    class(count_vectorizer),intent(in)::self
    integer,intent(in)::n
    real(dp),intent(out)::low,high
    logical,optional,intent(in)::check_relation
    logical::relation
    call require(self%max_features>=0,'CountVectorizer max_features must be nonnegative')
    call require(ieee_is_finite(self%min_df_fraction),'CountVectorizer min_df must be finite')
    if(self%min_df_fraction/=-1)then
      call require(ieee_is_finite(self%min_df_fraction),'CountVectorizer min_df must be finite')
      call require(self%min_df_fraction>=0.and.self%min_df_fraction<=1,'CountVectorizer invalid fractional min_df')
      low=self%min_df_fraction*n
    else
      call require(self%min_df>=1,'CountVectorizer integer min_df must be positive');low=self%min_df
    end if
    if(self%max_df_count/=-1)then
      call require(self%max_df_count>=1,'CountVectorizer integer max_df must be positive');high=self%max_df_count
    else
      call require(ieee_is_finite(self%max_df),'CountVectorizer max_df must be finite')
      call require(self%max_df>=0.and.self%max_df<=1,'CountVectorizer invalid fractional max_df');high=self%max_df*n
    end if
    relation=.true.;if(present(check_relation))relation=check_relation
    if(relation)call require(high>=low,'max_df corresponds to fewer documents than min_df')
  end subroutine
  subroutine append_tokens(buffer,used,tokens)
    type(feature_string),allocatable,intent(inout)::buffer(:)
    type(feature_string),intent(in)::tokens(:)
    integer,intent(inout)::used
    type(feature_string),allocatable::grown(:)
    integer::capacity,i
    call require(int(used,int64)+size(tokens,kind=int64)<huge(0),'CountVectorizer token count exceeds native range')
    if(.not.allocated(buffer))allocate(buffer(64))
    capacity=size(buffer)
    do while(capacity<used+size(tokens))
      call require(capacity<=huge(0)/2,'CountVectorizer token storage exceeds native range');capacity=capacity*2
    end do
    if(capacity/=size(buffer))then
      allocate(grown(capacity));grown(:used)=buffer(:used);call move_alloc(grown,buffer)
    end if
    do i=1,size(tokens);buffer(used+i)=tokens(i);end do
    used=used+size(tokens)
  end subroutine
  integer function word_index(vocabulary,word)result(idx)
    type(feature_string),intent(in)::vocabulary(:)
    character(*),intent(in)::word
    integer::lo,hi,mid
    lo=1;hi=size(vocabulary);idx=0
    do while(lo<=hi)
      mid=lo+(hi-lo)/2
      if(len(vocabulary(mid)%text)==len(word))then
        if(vocabulary(mid)%text==word)then
          idx=mid;return
        end if
      end if
      if(text_less(vocabulary(mid)%text,word))then
        lo=mid+1
      else
        hi=mid-1
      end if
    end do
  end function
  logical function text_less(a,b)result(less)
    character(*),intent(in)::a,b
    integer::n
    n=min(len(a),len(b))
    if(a(:n)==b(:n))then
      less=len(a)<len(b)
    else
      less=a(:n)<b(:n)
    end if
  end function
  integer function feature_index(self,word)result(index)
    class(count_vectorizer),intent(in)::self
    character(*),intent(in)::word
    if(allocated(self%lookup_terms_))then
      index=word_index(self%lookup_terms_,word)
      if(index>0)index=self%lookup_ids_(index)
    else
      index=word_index(self%feature_strings_,word)
    end if
  end function
  subroutine reset_idf(self)
    class(count_vectorizer),intent(inout)::self
    select type(self)
    class is(tfidf_vectorizer)
      if(allocated(self%tfidf%idf_))deallocate(self%tfidf%idf_)
      self%tfidf%n_features_in_=-1
    end select
  end subroutine
  subroutine clear_vocabulary(self)
    class(count_vectorizer),intent(inout)::self
    self%fixed_vocabulary_=.false.
    if(allocated(self%vocabulary_))deallocate(self%vocabulary_)
    if(allocated(self%feature_strings_))deallocate(self%feature_strings_)
    if(allocated(self%lookup_terms_))deallocate(self%lookup_terms_)
    if(allocated(self%lookup_ids_))deallocate(self%lookup_ids_)
    call reset_idf(self)
  end subroutine
  subroutine set_vocab_chars(self,terms,indices)
    class(count_vectorizer),intent(inout)::self
    character(*),intent(in)::terms(:)
    integer,optional,intent(in)::indices(:)
    call set_vocab_strings(self,strings(terms),indices)
  end subroutine
  subroutine set_vocab_strings(self,terms,indices)
    class(count_vectorizer),intent(inout)::self
    type(feature_string),intent(in)::terms(:)
    integer,optional,intent(in)::indices(:)
    type(string_label_encoder)::encoder
    type(feature_string),allocatable::ordered(:)
    integer,allocatable::ids(:)
    logical,allocatable::seen(:)
    integer::n,i,j,width
    call require(size(terms,kind=int64)>0.and.size(terms,kind=int64)<huge(0),'empty fixed text vocabulary')
    n=size(terms);call encoder%fit(terms)
    call require(size(encoder%classes_)==n,'duplicate term in fixed text vocabulary')
    allocate(ids(n),ordered(n),seen(n));seen=.false.
    ids=[(i-1,i=1,n)]
    if(present(indices))then
      call require(size(indices)==n,'fixed vocabulary term/index lengths differ');ids=indices
    end if
    call require(all(ids>=0).and.all(ids<n),'fixed vocabulary indices must cover zero-based range')
    do i=1,n
      call require(.not.seen(ids(i)+1),'fixed vocabulary contains repeated indices')
      seen(ids(i)+1)=.true.;ordered(ids(i)+1)=terms(i)
    end do
    call self%clear_vocabulary();self%feature_strings_=ordered;self%lookup_terms_=encoder%classes_
    allocate(self%lookup_ids_(n));width=0
    do i=1,n
      j=word_index(self%lookup_terms_,ordered(i)%text);self%lookup_ids_(j)=i
      width=max(width,len(ordered(i)%text))
    end do
    allocate(character(width)::self%vocabulary_(n))
    do i=1,n;self%vocabulary_(i)=ordered(i)%text;end do
    self%fixed_vocabulary_=.true.
  end subroutine
  function inverse_term(term)result(value)
    type(feature_string),intent(in)::term
    type(feature_string)::value
    integer::last
    ! Source inverse builds a NumPy Unicode array, whose scalar conversion
    ! drops trailing NUL padding. The object-array name getter preserves it.
    last=len(term%text)
    do while(last>0)
      if(iachar(term%text(last:last))/=0)exit
      last=last-1
    end do
    value%text=term%text(:last)
  end function
  function inverse_dense(self,x)result(rows)
    class(count_vectorizer),intent(in)::self
    real(dp),intent(in)::x(:,:)
    type(feature_row),allocatable::rows(:)
    integer::i,j,n,k
    call require(allocated(self%feature_strings_),'count vectorizer is not fitted');call check_x(x)
    allocate(rows(size(x,1)))
    do i=1,size(x,1)
      n=count(x(i,:)/=0);allocate(rows(i)%tokens(n));k=0
      do j=1,size(x,2)
        if(x(i,j)==0)cycle
        call require(j<=size(self%feature_strings_),'inverse text feature index exceeds vocabulary')
        k=k+1;rows(i)%tokens(k)=inverse_term(self%feature_strings_(j))
      end do
    end do
  end function
  function inverse_sparse(self,x)result(rows)
    class(count_vectorizer),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(feature_row),allocatable::rows(:)
    integer::i,e,n,k
    call require(allocated(self%feature_strings_),'count vectorizer is not fitted');call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'inverse text matrix must be nonempty')
    call require(all(ieee_is_finite(x%data)),'inverse text matrix must be finite')
    allocate(rows(x%n_rows))
    do i=1,x%n_rows
      n=count(x%data(x%indptr(i):x%indptr(i+1)-1)/=0);allocate(rows(i)%tokens(n));k=0
      do e=x%indptr(i),x%indptr(i+1)-1
        if(x%data(e)==0)cycle
        call require(x%indices(e)<=size(self%feature_strings_),'inverse text feature index exceeds vocabulary')
        k=k+1;rows(i)%tokens(k)=inverse_term(self%feature_strings_(x%indices(e)))
      end do
    end do
  end function
  function learn_counts(self,documents)result(matrix)
    class(count_vectorizer),intent(inout)::self
    type(feature_string),intent(in)::documents(:)
    type(csr_matrix)::matrix,all_counts
    type(hashing_vectorizer)::analyzer
    type(string_label_encoder)::encoder
    type(feature_string),allocatable::buffer(:),tokens(:)
    real(dp),allocatable::df(:),totals(:)
    integer,allocatable::order(:),candidates(:),map(:),first_rank(:),row_columns(:)
    real(dp),allocatable::row_values(:)
    logical,allocatable::keep(:),selected(:)
    integer::i,j,k,used,width,n,stored,e
    real(dp)::low,high
    if(self%fixed_vocabulary_)then
      call thresholds(self,size(documents),low,high,check_relation=.false.)
      matrix=count_csr_strings(self,documents);return
    end if
    if(allocated(self%lookup_terms_))deallocate(self%lookup_terms_)
    if(allocated(self%lookup_ids_))deallocate(self%lookup_ids_)
    call require(size(documents,kind=int64)>0.and.size(documents,kind=int64)<huge(0),'text documents must be nonempty')
    call thresholds(self,size(documents),low,high);analyzer=analyzer_for(self);used=0
    do i=1,size(documents)
      call require(allocated(documents(i)%text),'CountVectorizer document is unallocated')
      tokens=analyzer%analyze(documents(i)%text);call append_tokens(buffer,used,tokens)
    end do
    call require(used>0,'empty text vocabulary')
    call encoder%fit(buffer(:used));n=size(encoder%classes_);width=0
    do i=1,n;width=max(width,len(encoder%classes_(i)%text));end do
    if(allocated(self%vocabulary_))deallocate(self%vocabulary_)
    allocate(character(width)::self%vocabulary_(n))
    self%feature_strings_=encoder%classes_
    do i=1,n;self%vocabulary_(i)=encoder%classes_(i)%text;end do
    allocate(first_rank(n));first_rank=0;k=0
    do i=1,used
      j=word_index(self%feature_strings_,buffer(i)%text)
      if(first_rank(j)/=0)cycle
      k=k+1;first_rank(j)=k
    end do
    all_counts=count_csr_strings(self,documents)
    ! Source first sorts CSR rows by insertion IDs, then remaps vocabulary IDs
    ! to lexical order without sorting the remapped rows. Transform sorts anew.
    do i=1,all_counts%n_rows
      j=all_counts%indptr(i);k=all_counts%indptr(i+1)-1
      row_columns=all_counts%indices(j:k);row_values=all_counts%data(j:k)
      order=numpy_argsort(real(first_rank(row_columns),dp))
      all_counts%indices(j:k)=row_columns(order);all_counts%data(j:k)=row_values(order)
    end do
    allocate(df(n),totals(n));df=0;totals=0
    do e=1,all_counts%nnz()
      j=all_counts%indices(e);df(j)=df(j)+1;totals(j)=totals(j)+all_counts%data(e)
    end do
    keep=df>=low.and.df<=high
    if(self%max_features>0.and.count(keep)>self%max_features)then
      candidates=pack([(i,i=1,n)],keep);order=numpy_argsort(-totals(candidates))
      allocate(selected(n));selected=.false.;selected(candidates(order(:self%max_features)))=.true.;keep=keep.and.selected
    end if
    call require(any(keep),'no terms remain after document frequency filtering')
    allocate(map(n));stored=0
    do i=1,n
      if(keep(i))stored=stored+1
      map(i)=stored
    end do
    matrix%n_rows=all_counts%n_rows;matrix%n_cols=stored
    allocate(matrix%indptr(matrix%n_rows+1));matrix%indptr(1)=1
    stored=0
    do i=1,matrix%n_rows
      do e=all_counts%indptr(i),all_counts%indptr(i+1)-1
        if(keep(all_counts%indices(e)))stored=stored+1
      end do
      matrix%indptr(i+1)=stored+1
    end do
    allocate(matrix%indices(stored),matrix%data(stored));k=0
    do e=1,all_counts%nnz()
      j=all_counts%indices(e);if(.not.keep(j))cycle
      k=k+1;matrix%indices(k)=map(j);matrix%data(k)=all_counts%data(e)
    end do
    self%vocabulary_=pack(self%vocabulary_,keep)
    self%feature_strings_=pack(self%feature_strings_,keep)
  end function
  function count_csr_strings(self,documents)result(matrix)
    class(count_vectorizer),intent(in)::self
    type(feature_string),intent(in)::documents(:)
    type(csr_matrix)::matrix
    type(hashing_vectorizer)::analyzer
    type(feature_string),allocatable::tokens(:)
    real(dp),allocatable::totals(:),values(:),grown_values(:)
    integer,allocatable::touched(:),columns(:),grown_columns(:),order(:)
    integer::i,j,k,n,used,count,capacity,new_capacity
    call require(allocated(self%vocabulary_),'count vectorizer is not fitted')
    call require(allocated(self%feature_strings_),'count vectorizer exact feature keys are not fitted')
    n=size(self%vocabulary_);call require(n>0,'count vectorizer has empty vocabulary')
    call require(size(documents,kind=int64)<huge(0),'CountVectorizer document count exceeds native range')
    analyzer=analyzer_for(self);allocate(totals(n),touched(n));totals=0
    matrix%n_rows=size(documents);matrix%n_cols=n;allocate(matrix%indptr(matrix%n_rows+1));matrix%indptr(1)=1
    capacity=64;count=0;allocate(columns(capacity),values(capacity))
    do i=1,size(documents)
      call require(allocated(documents(i)%text),'CountVectorizer document is unallocated')
      tokens=analyzer%analyze(documents(i)%text);used=0
      do j=1,size(tokens)
        k=feature_index(self,tokens(j)%text);if(k==0)cycle
        if(totals(k)==0)then
          used=used+1;touched(used)=k
        end if
        totals(k)=totals(k)+1
      end do
      call require(int(count,int64)+used<huge(0),'CountVectorizer CSR stored count exceeds native range')
      if(count+used>capacity)then
        new_capacity=capacity
        do while(new_capacity<count+used)
          call require(new_capacity<=huge(0)/2,'CountVectorizer CSR storage exceeds native range');new_capacity=2*new_capacity
        end do
        allocate(grown_columns(new_capacity),grown_values(new_capacity))
        grown_columns(:count)=columns(:count);grown_values(:count)=values(:count)
        call move_alloc(grown_columns,columns);call move_alloc(grown_values,values);capacity=new_capacity
      end if
      order=numpy_argsort(real(touched(:used),dp))
      do j=1,used
        k=touched(order(j));count=count+1;columns(count)=k;values(count)=totals(k)
        if(self%binary)values(count)=1
        totals(k)=0
      end do
      matrix%indptr(i+1)=count+1
    end do
    matrix%indices=columns(:count);matrix%data=values(:count)
  end function
  function feature_names(self)result(names)
    class(count_vectorizer),intent(in)::self
    character(:),allocatable::names(:)
    call require(allocated(self%vocabulary_),'count vectorizer is not fitted');names=self%vocabulary_
  end function
  function feature_strings(self)result(names)
    class(count_vectorizer),intent(in)::self
    type(feature_string),allocatable::names(:)
    call require(allocated(self%feature_strings_),'count vectorizer is not fitted');names=self%feature_strings_
  end function
  subroutine count_fit_chars(self,documents)
    class(count_vectorizer),intent(inout)::self
    character(*),intent(in)::documents(:)
    call self%fit(strings(documents))
  end subroutine
  function count_transform_chars(self,documents)result(out)
    class(count_vectorizer),intent(in)::self
    character(*),intent(in)::documents(:)
    real(dp),allocatable::out(:,:)
    out=self%transform(strings(documents))
  end function
  function count_csr_chars(self,documents)result(out)
    class(count_vectorizer),intent(in)::self
    character(*),intent(in)::documents(:)
    type(csr_matrix)::out
    out=self%transform_csr(strings(documents))
  end function
  function count_fit_transform_chars(self,documents)result(out)
    class(count_vectorizer),intent(inout)::self
    character(*),intent(in)::documents(:)
    real(dp),allocatable::out(:,:)
    out=self%fit_transform(strings(documents))
  end function
  function count_fit_csr_chars(self,documents)result(out)
    class(count_vectorizer),intent(inout)::self
    character(*),intent(in)::documents(:)
    type(csr_matrix)::out
    out=self%fit_transform_csr(strings(documents))
  end function
  subroutine count_fit_strings(self,documents)
    class(count_vectorizer),intent(inout)::self
    type(feature_string),intent(in)::documents(:)
    type(csr_matrix)::matrix
    matrix=learn_counts(self,documents)
  end subroutine
  function count_fit_csr_strings(self,documents)result(matrix)
    class(count_vectorizer),intent(inout)::self
    type(feature_string),intent(in)::documents(:)
    type(csr_matrix)::matrix
    matrix=learn_counts(self,documents)
  end function
  function count_transform_strings(self,documents)result(out)
    class(count_vectorizer),intent(in)::self
    type(feature_string),intent(in)::documents(:)
    real(dp),allocatable::out(:,:)
    type(csr_matrix)::matrix
    matrix=self%transform_csr(documents)
    call require(int(matrix%n_rows,int64)*matrix%n_cols<=huge(0),'text dense result exceeds native range')
    out=matrix%to_dense()
  end function
  function count_fit_transform_strings(self,documents)result(out)
    class(count_vectorizer),intent(inout)::self
    type(feature_string),intent(in)::documents(:)
    real(dp),allocatable::out(:,:)
    type(csr_matrix)::matrix
    matrix=self%fit_transform_csr(documents)
    call require(int(matrix%n_rows,int64)*matrix%n_cols<=huge(0),'text dense result exceeds native range')
    out=matrix%to_dense()
  end function
  subroutine tfidf_controls(self)
    class(tfidf_transformer),intent(in)::self
    call require(any(self%norm==[character(8)::'none','l1','l2']),'unsupported TF-IDF norm')
  end subroutine
  subroutine valid_counts(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'TF-IDF count matrix must be nonempty')
    call require(all(ieee_is_finite(x%data)),'TF-IDF counts must be finite')
  end subroutine
  subroutine tfidf_fit_sparse(self,x)
    class(tfidf_transformer),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::df(:)
    real(dp)::samples
    integer::e
    call tfidf_controls(self);call valid_counts(x);self%n_features_in_=x%n_cols
    if(.not.self%use_idf)return
    allocate(df(x%n_cols));df=0
    do e=1,x%nnz();df(x%indices(e))=df(x%indices(e))+1;end do
    samples=x%n_rows
    if(self%smooth_idf)then
      samples=samples+1;df=df+1
    end if
    self%idf_=df
    do e=1,x%n_cols
      self%idf_(e)=ieee_difference(log(ieee_quotient(samples,df(e))),-1._dp)
    end do
  end subroutine
  subroutine tfidf_fit_dense(self,x)
    class(tfidf_transformer),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    call check_x(x);call tfidf_fit_sparse(self,csr_from_dense(x))
  end subroutine
  real(dp) function quiet_log(x)result(value)
    real(dp),intent(in)::x
    value=ieee_value(0._dp,ieee_quiet_nan)
    if(x<0)return
    if(x==0)then
      value=ieee_value(0._dp,ieee_negative_inf)
    else
      value=log(x)
    end if
  end function
  function tfidf_transform_sparse(self,x)result(z)
    class(tfidf_transformer),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z
    integer::n,e,i
    real(dp)::scale
    call tfidf_controls(self);call valid_counts(x)
    n=self%n_features_in_;if(n<0.and.allocated(self%idf_))n=size(self%idf_)
    call require(n>=0,'TF-IDF transformer is not fitted')
    call require(x%n_cols==n,'TF-IDF feature count mismatch');z=x
    if(self%sublinear_tf)then
      do e=1,z%nnz();z%data(e)=ieee_difference(quiet_log(z%data(e)),-1._dp);end do
    end if
    if(allocated(self%idf_))then
      do e=1,z%nnz()
        call require(z%indices(e)<=size(self%idf_),'TF-IDF IDF feature count mismatch')
        z%data(e)=ieee_product(z%data(e),self%idf_(z%indices(e)))
      end do
    end if
    if(self%norm=='none')return
    call require(all(ieee_is_finite(z%data)),'TF-IDF normalization requires finite weighted data')
    do i=1,z%n_rows
      scale=0
      do e=z%indptr(i),z%indptr(i+1)-1
        if(self%norm=='l1')then
          scale=ieee_difference(scale,-abs(z%data(e)))
        else
          scale=ieee_difference(scale,-ieee_product(z%data(e),z%data(e)))
        end if
      end do
      if(self%norm=='l2')scale=sqrt(scale)
      if(scale==0)cycle
      do e=z%indptr(i),z%indptr(i+1)-1;z%data(e)=ieee_quotient(z%data(e),scale);end do
    end do
  end function
  function tfidf_transform_dense(self,x)result(z)
    class(tfidf_transformer),intent(in)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    type(csr_matrix)::matrix
    call check_x(x);matrix=tfidf_transform_sparse(self,csr_from_dense(x));z=matrix%to_dense()
  end function
  function tfidf_fit_transform_sparse(self,x)result(z)
    class(tfidf_transformer),intent(inout)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z
    call self%fit(x);z=self%transform(x)
  end function
  function tfidf_fit_transform_dense(self,x)result(z)
    class(tfidf_transformer),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),allocatable::z(:,:)
    call self%fit(x);z=self%transform(x)
  end function
  subroutine tfidf_vector_fit(self,documents)
    class(tfidf_vectorizer),intent(inout)::self
    type(feature_string),intent(in)::documents(:)
    type(csr_matrix)::counts
    counts=learn_counts(self,documents);call self%tfidf%fit(counts)
  end subroutine
  function tfidf_vector_transform(self,documents)result(z)
    class(tfidf_vectorizer),intent(in)::self
    type(feature_string),intent(in)::documents(:)
    type(csr_matrix)::z,counts
    counts=count_csr_strings(self,documents);z=self%tfidf%transform(counts)
  end function
  function tfidf_vector_fit_transform(self,documents)result(z)
    class(tfidf_vectorizer),intent(inout)::self
    type(feature_string),intent(in)::documents(:)
    type(csr_matrix)::z,counts
    counts=learn_counts(self,documents);z=self%tfidf%fit_transform(counts)
  end function
end module
