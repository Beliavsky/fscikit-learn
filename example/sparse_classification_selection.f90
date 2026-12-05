program sparse_classification_selection
 use sklearn,only:dp,select_fpr,csc_matrix,csr_matrix,csc_from_arrays
 implicit none
 type(select_fpr)::model
 type(csc_matrix)::x
 type(csr_matrix)::z
 x=csc_from_arrays(6,2,[1,7,13],[1,2,3,4,5,6,1,2,3,4,5,6], &
  [0._dp,1._dp,0._dp,9._dp,10._dp,9._dp,1._dp,2._dp,3._dp,1._dp,2._dp,3._dp])
 z=model%fit_transform(x,[0,0,0,1,1,1])
 print *,'Sparse classification ANOVA scores:',model%scores_
 print *,'Selected CSR columns:',z%n_cols
end program
