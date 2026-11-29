program test_text_csr
  use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_vectorizer,tfidf_transformer
  use sklearn_feature_extraction,only:feature_string
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  implicit none
  type(count_vectorizer)::count,chars
  type(tfidf_vectorizer)::tfidf
  type(tfidf_transformer)::weights,plain
  type(feature_string)::docs(3),query(1)
  type(feature_string),allocatable::names(:)
  type(csr_matrix)::a,b,raw
  real(dp),allocatable::dense(:,:),idf(:)
  docs(1)%text='the red fox jumps';docs(2)%text='the red fox';docs(3)%text='a blue fox'
  count%ngram_max=2;count%english_stop_words=.true.
  a=count%fit_transform_csr(docs);names=count%get_feature_strings_out()
  call require(a%n_rows==3.and.a%n_cols==7,'count word/bigram vocabulary')
  call require(names(1)%text=='blue'.and.names(7)%text=='red fox','ordered dynamic feature names')
  dense=count%transform(docs);call require(all(dense==a%to_dense()),'CSR counts equal dense adapter')
  names(1)%text='changed';names=count%get_feature_strings_out()
  call require(names(1)%text=='blue','owned feature strings')
  query(1)%text=repeat('x',513);a=count%fit_transform_csr(query);names=count%get_feature_strings_out()
  call require(len(names(1)%text)==513.and.a%data(1)==1,'tokens beyond old 128 character limit')
  chars%analyzer='char';chars%ngram_max=2;query(1)%text='a '
  a=chars%fit_transform_csr(query);names=chars%get_feature_strings_out()
  call require(size(names)==3.and.len(names(2)%text)==1.and.len(names(3)%text)==2,'trailing-space feature distinction')
  tfidf%analyzer='char_wb';tfidf%ngram_min=2;tfidf%ngram_max=3
  a=tfidf%fit_transform_csr(docs);dense=tfidf%transform(docs)
  call require(maxval(abs(dense-a%to_dense()))<1.e-14_dp,'TF-IDF inherited CSR/dense dispatch')
  raw=csr_from_arrays(2,3,[1,4,6],[2,1,2,3,1],[0._dp,2._dp,1._dp,3._dp,-1._dp])
  weights%norm='none';a=weights%fit_transform(raw)
  call require(all(a%indices==raw%indices).and.all(a%indptr==raw%indptr),'TF-IDF raw CSR structure retained')
  call require(abs(weights%idf_(2)-1._dp)<1.e-14_dp,'stored zero and duplicate document frequencies')
  idf=weights%idf_;weights%use_idf=.false.;call weights%fit(raw)
  call require(all(weights%idf_==idf),'Source retains existing IDF when refitting with use_idf false')
  plain%use_idf=.false.;plain%norm='none';a=plain%fit_transform(raw)
  call require(.not.allocated(plain%idf_).and.all(a%data==raw%data),'fresh use_idf false stores feature count only')
  plain%sublinear_tf=.true.;b=plain%transform(raw)
  call require(.not.ieee_is_finite(b%data(1)).and.ieee_is_nan(b%data(5)),'quiet sublinear signed/stored-zero counts')
  call require(all(raw%data==[0._dp,2._dp,1._dp,3._dp,-1._dp]),'TF-IDF does not mutate source counts')
  print *,'text CSR analyzers, dynamic names, inherited dispatch and raw TF-IDF: PASS'
end program
