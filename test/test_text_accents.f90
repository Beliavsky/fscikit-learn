program test_text_accents
  use sklearn_feature_extraction_text,only:strip_accents_unicode,strip_accents_ascii,count_vectorizer,tfidf_vectorizer
  use sklearn_hashing_text,only:hashing_vectorizer
  use sklearn_feature_extraction,only:feature_string
  use sklearn_unicode_text,only:unicode_encode
  use sklearn_common,only:require,dp
  implicit none
  type(count_vectorizer)::count
  type(tfidf_vectorizer)::tfidf
  type(hashing_vectorizer)::hash
  type(feature_string)::docs(2)
  type(feature_string),allocatable::tokens(:)
  real(dp),allocatable::x(:,:)
  character(:),allocatable::s
  s=unicode_encode([233,64259,931,44033,7838,769,65039])
  call require(strip_accents_unicode(s)==unicode_encode([101,102,102,105,931,4352,4449,4520,7838,65039]), &
    'NFKD, Hangul, class-zero marks and non-transliterated sharp S')
  call require(strip_accents_ascii(s)=='effi','ASCII discards characters lacking ASCII equivalents')
  call require(strip_accents_unicode('a'//achar(0)//'  ')== 'a'//achar(0)//'  ','controls and spaces preserved')
  call require(strip_accents_ascii('')=='','empty input')
  hash%strip_accents='unicode';hash%token_min_length=1
  tokens=hash%analyze(unicode_encode([65,931,769]))
  call require(size(tokens)==1,'lower and strip token count')
  call require(tokens(1)%text==unicode_encode([97,962]),'lowercase final sigma precedes accent stripping')
  docs(1)%text=unicode_encode([67,65,70,201]);docs(2)%text='cafe'
  count%strip_accents='unicode';x=count%fit_transform(docs)
  call require(all(shape(x)==[2,1]).and.all(x==1),'CountVectorizer accent merges')
  tfidf%strip_accents='ascii';x=tfidf%fit_transform(docs)
  call require(all(shape(x)==[2,1]).and.all(x==1),'TfidfVectorizer inherited accent mode')
  hash%strip_accents='none';tokens=hash%analyze(docs(1)%text)
  call require(tokens(1)%text==unicode_encode([99,97,102,233]),'none preserves accented lowercase')
  print *,'text accent helpers and shared vectorizer controls: PASS'
end program
