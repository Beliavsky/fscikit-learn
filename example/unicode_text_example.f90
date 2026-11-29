program unicode_text_example
  use sklearn_feature_extraction_text,only:count_vectorizer
  use sklearn_feature_extraction,only:feature_string
  use sklearn_unicode_text,only:unicode_encode
  use sklearn_sparse,only:csr_matrix
  implicit none
  type(count_vectorizer)::model
  type(feature_string)::docs(2)
  type(feature_string),allocatable::names(:)
  type(csr_matrix)::counts
  integer::i
  docs(1)%text=unicode_encode([67,65,70,201,32,927,931])
  docs(2)%text=unicode_encode([99,97,102,233,32,20013,25991])
  counts=model%fit_transform_csr(docs);names=model%get_feature_strings_out()
  print *,'UTF-8 documents, features, stored entries:',counts%n_rows,counts%n_cols,counts%nnz()
  do i=1,size(names);print *,i,names(i)%text;end do
end program
