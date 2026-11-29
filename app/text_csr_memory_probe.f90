program text_csr_memory_probe
  use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_vectorizer
  use sklearn_feature_extraction,only:feature_string
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::n=30000
  type(count_vectorizer)::count
  type(tfidf_vectorizer)::tfidf
  type(feature_string),allocatable::docs(:)
  type(csr_matrix)::matrix,query
  character(64)::text
  integer::i
  allocate(docs(n))
  do i=1,n
    write(text,'("word",i8.8," group",i2.2," common")')i,mod(i,97);docs(i)%text=trim(text)
  end do
  count%ngram_max=2;matrix=count%fit_transform_csr(docs)
  call require(matrix%n_cols>2*n.and.matrix%nnz()==5*n,'large learned count CSR geometry')
  call require(all(matrix%data==1),'large learned count CSR values')
  query=count%transform_csr(docs(:3));call require(query%nnz()==15,'large count query')
  tfidf%ngram_max=2;matrix=tfidf%fit_transform_csr(docs)
  call require(matrix%n_cols>2*n.and.matrix%nnz()==5*n,'large learned TF-IDF CSR geometry')
  call require(abs(sum(matrix%data**2)-n)<1.e-6_dp,'large learned TF-IDF normalization')
  query=tfidf%transform_csr(docs(:3));call require(query%nnz()==15,'large TF-IDF query')
  print *,'large learned text CSR: PASS',n,matrix%n_cols,matrix%nnz()
end program
