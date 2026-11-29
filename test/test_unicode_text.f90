program test_unicode_text
  use sklearn_unicode_text
  use sklearn_hashing_text,only:hashing_vectorizer
  use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_vectorizer
  use sklearn_feature_extraction,only:feature_string
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  implicit none
  type(hashing_vectorizer)::hash
  type(count_vectorizer)::count
  type(tfidf_vectorizer)::tfidf
  type(feature_string)::docs(2)
  type(feature_string),allocatable::tokens(:),names(:)
  type(csr_matrix)::matrix
  integer,allocatable::points(:)
  character(:),allocatable::text
  points=[0,127,128,2047,2048,55295,57344,65535,65536,1114111]
  text=unicode_encode(points)
  call require(all(unicode_decode(text)==points),'UTF-8 scalar boundaries round trip')
  call require(unicode_word(233).and.unicode_word(20013).and..not.unicode_word(769),'Unicode word categories')
  call require(unicode_space(160).and.unicode_space(8239).and..not.unicode_space(8203),'Unicode whitespace')
  call require(all(unicode_lower([304,65])==[105,775,97]),'full lowercase expansion')
  call require(all(unicode_lower([927,931])==[959,962]),'Greek final sigma')
  call require(all(unicode_lower([927,931,913])==[959,963,945]),'Greek medial sigma')
  call require(all(unicode_lower([65,837,931])==[97,837,962]),'case-ignorable cased mark in sigma context')
  hash%token_min_length=1
  tokens=hash%analyze(unicode_encode([201,67,79,76,69,32,927,931]))
  call require(size(tokens)==2.and.tokens(1)%text==unicode_encode([233,99,111,108,101]),'Unicode word analysis')
  call require(tokens(2)%text==unicode_encode([959,962]),'contextual lowercase reaches analyzer')
  hash%analyzer='char';hash%ngram_min=2;hash%ngram_max=2
  tokens=hash%analyze(unicode_encode([233,128515]))
  call require(size(tokens)==1.and.len(tokens(1)%text)==6,'character grams count code points, encode UTF-8')
  docs(1)%text=unicode_encode([67,65,70,201]);docs(2)%text=unicode_encode([99,97,102,233])
  matrix=count%fit_transform_csr(docs);names=count%get_feature_strings_out()
  call require(matrix%n_cols==1.and.all(matrix%data==1),'learned Unicode counts')
  call require(names(1)%text==docs(2)%text,'Unicode feature name')
  call count%set_vocabulary(names);matrix=count%transform_csr(docs)
  call require(matrix%n_cols==1.and.all(matrix%data==1),'fixed Unicode vocabulary matches decoded documents')
  matrix=tfidf%fit_transform_csr(docs);call require(all(matrix%data==1),'Unicode TF-IDF')
  print *,'Unicode UTF-8, word/space, lowercase context and all text models: PASS'
end program
