program text_csr_example
  use sklearn_feature_extraction_text,only:tfidf_vectorizer
  use sklearn_feature_extraction,only:feature_string
  use sklearn_sparse,only:csr_matrix
  implicit none
  type(tfidf_vectorizer)::model
  type(csr_matrix)::features
  type(feature_string),allocatable::names(:)
  integer::i
  model%ngram_max=2;model%english_stop_words=.true.
  features=model%fit_transform_csr([character(40)::'The red fox jumps.','The blue fox runs.','A red dog runs.'])
  names=model%get_feature_strings_out()
  print *,'Documents, features, stored entries:',features%n_rows,features%n_cols,features%nnz()
  do i=1,size(names);print *,i,names(i)%text;end do
end program
