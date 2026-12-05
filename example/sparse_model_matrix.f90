program sparse_model_matrix
 use sklearn,only:dp,select_from_model,ridge,csr_matrix,csc_matrix,csc_from_arrays
 implicit none
 type(select_from_model)::selector
 type(ridge)::model
 type(csc_matrix)::x
 type(csr_matrix)::selected
 real(dp)::y(4,2)
 x=csc_from_arrays(4,2,[1,3,5],[1,3,2,4],[1._dp,2._dp,1._dp,1._dp])
 y(:,1)=[2._dp,0._dp,4._dp,0._dp];y(:,2)=y(:,1)*3
 model%solver='lsqr';selected=selector%fit_transform(x,y,model)
 print *,'Joint sparse selected columns:',selected%n_cols
 print *,'Joint sparse importance scores:',selector%feature_importances()
end program
