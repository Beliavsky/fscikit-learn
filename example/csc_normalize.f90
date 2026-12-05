program csc_normalize
 use sklearn,only:dp,normalizer,normalize,normalize_columns,csc_matrix,csc_from_arrays,csr_matrix
 implicit none
 type(normalizer)::model
 type(csc_matrix)::x,columns
 type(csr_matrix)::rows
 real(dp),allocatable::norms(:)
 x=csc_from_arrays(3,2,[1,3,4],[2,1,1],[4._dp,3._dp,4._dp])
 rows=model%fit_transform(x)
 print *,'CSR normalized CSC rows:',rows%data
 columns=normalize_columns(x,'max',norms)
 print *,'CSC normalized columns:',columns%data
 print *,'Column max norms:',norms
end program
