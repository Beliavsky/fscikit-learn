program text_fixed_example
  use sklearn_feature_extraction_text,only:count_vectorizer
  use sklearn_feature_extraction,only:feature_row
  use sklearn_sparse,only:csr_matrix
  implicit none
  type(count_vectorizer)::model
  type(csr_matrix)::counts
  type(feature_row),allocatable::inverse(:)
  integer::i,j
  call model%set_vocabulary([character(8)::'red','fox','blue'],[2,0,1])
  counts=model%transform_csr([character(32)::'red fox red','unknown blue'])
  inverse=model%inverse_transform(counts)
  do i=1,size(inverse)
    print *,'Document',i
    do j=1,size(inverse(i)%tokens);print *,inverse(i)%tokens(j)%text;end do
  end do
end program
