program text_fixed_memory_probe
  use sklearn_feature_extraction_text,only:count_vectorizer,tfidf_vectorizer
  use sklearn_feature_extraction,only:feature_string,feature_row
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  implicit none
  integer,parameter::n=30000,p=60000
  type(count_vectorizer)::model
  type(tfidf_vectorizer)::weighted
  type(feature_string),allocatable::terms(:),docs(:)
  type(feature_row),allocatable::inverse(:)
  type(csr_matrix)::x
  integer,allocatable::ids(:)
  integer::i
  character(64)::text
  allocate(terms(p),docs(n),ids(p))
  do i=1,p
    write(text,'("term",i8.8)')i;terms(i)%text=trim(text);ids(i)=p-i
  end do
  do i=1,n
    docs(i)%text=terms(i)%text//' '//terms(i+1)%text
  end do
  call model%set_vocabulary(terms,ids)
  model%min_df=100000;model%max_df_count=1;model%max_features=1
  x=model%fit_transform_csr(docs)
  call require(x%n_cols==p.and.x%nnz()==2*n.and.all(x%data==1),'large fixed count ignores pruning')
  inverse=model%inverse_transform(x)
  call require(size(inverse)==n.and.size(inverse(1)%tokens)==2,'large sparse inverse geometry')
  call require(inverse(1)%tokens(1)%text==terms(2)%text,'large sparse inverse follows feature ID order')
  deallocate(inverse)
  call weighted%set_vocabulary(terms,ids);x=weighted%fit_transform_csr(docs)
  call require(x%n_cols==p.and.x%nnz()==2*n,'large fixed TF-IDF geometry')
  call require(abs(sum(x%data**2)-n)<1.e-6_dp,'large fixed TF-IDF row norms')
  print *,'large fixed text CSR: PASS',n,p,x%nnz()
end program
