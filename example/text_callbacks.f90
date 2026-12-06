program text_callbacks
 use sklearn,only:count_vectorizer,feature_string,csr_matrix
 implicit none
 type(count_vectorizer)::model
 type(feature_string)::docs(2)
 type(csr_matrix)::counts
 docs(1)%text='red|green';docs(2)%text='green|blue'
 model%analyzer='callable';model%analyzer_function=>features
 counts=model%fit_transform_csr(docs)
 print *,'Callable text counts:',counts%n_rows,counts%n_cols,counts%nnz()
contains
 function features(document)result(tokens)
  character(*),intent(in)::document
  type(feature_string),allocatable::tokens(:)
  integer::position
  position=index(document,'|');allocate(tokens(2))
  tokens(1)%text=document(:position-1);tokens(2)%text=document(position+1:)
 end function
end program
