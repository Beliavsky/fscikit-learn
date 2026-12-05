program sparse_model_selection
 use sklearn,only:dp,select_from_model,linear_regression,csr_matrix,csc_matrix,csc_from_arrays
 implicit none
 type(select_from_model)::selector
 type(linear_regression)::base
 type(csc_matrix)::x,back
 type(csr_matrix)::selected
 x=csc_from_arrays(3,3,[1,2,3,4],[1,2,3],[2._dp,5._dp,7._dp])
 base%coef_=[0._dp,3._dp,0._dp];selector%prefit=.true.
 selected=selector%fit_transform(x,base);back=selector%inverse_transform(selected)
 print *,'Sparse model selected columns:',selected%n_cols
 print *,'Sparse model restored columns:',back%n_cols
end program
