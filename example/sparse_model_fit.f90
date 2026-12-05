program sparse_model_fit
 use sklearn,only:dp,select_from_model,ridge,csr_matrix,csc_matrix,csc_from_arrays
 implicit none
 type(select_from_model)::selector
 type(ridge)::model
 type(csc_matrix)::x
 type(csr_matrix)::selected
 x=csc_from_arrays(4,2,[1,3,5],[1,3,2,4],[1._dp,2._dp,1._dp,1._dp])
 model%solver='lsqr';selected=selector%fit_transform(x,[2._dp,0._dp,4._dp,0._dp],model)
 print *,'Sparse fitted model selected columns:',selected%n_cols
 print *,'Sparse fitted model input columns:',selector%n_features_in_
end program
