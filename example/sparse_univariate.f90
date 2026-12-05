program sparse_univariate
 use sklearn,only:dp,select_fpr,csc_matrix,csr_matrix,csc_from_arrays
 implicit none
 type(select_fpr)::model
 type(csc_matrix)::x,back
 type(csr_matrix)::z
 x=csc_from_arrays(3,3,[1,3,4,5],[1,3,2,1],[2._dp,7._dp,5._dp,8._dp])
 call model%fit_scores([3._dp,2._dp,1._dp],[.01_dp,.2_dp,.03_dp])
 z=model%transform(x);back=model%inverse_transform(z)
 print *,'Sparse univariate selected columns:',z%n_cols
 print *,'Restored CSC columns:',back%n_cols
end program
