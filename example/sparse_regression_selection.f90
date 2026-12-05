program sparse_regression_selection
 use sklearn,only:dp,select_fpr,csc_matrix,csr_matrix,csc_from_arrays,r_regression
 implicit none
 type(select_fpr)::model
 type(csc_matrix)::x
 type(csr_matrix)::z
 real(dp),allocatable::correlation(:)
 x=csc_from_arrays(7,2,[1,8,12],[1,2,3,4,5,6,7,1,3,5,7], &
  [-3._dp,-2._dp,-1._dp,0._dp,1._dp,2._dp,3._dp,1._dp,1._dp,1._dp,1._dp])
 correlation=r_regression(x,[-3._dp,-1._dp,-1._dp,0._dp,1._dp,1._dp,3._dp])
 z=model%fit_transform(x,[-3._dp,-1._dp,-1._dp,0._dp,1._dp,1._dp,3._dp])
 print *,'Sparse regression correlations:',correlation
 print *,'Selected CSR columns:',z%n_cols
end program
