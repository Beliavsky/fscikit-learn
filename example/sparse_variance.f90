program sparse_variance
 use sklearn,only:dp,variance_threshold,csc_matrix,csr_matrix,csc_from_arrays
 implicit none
 type(variance_threshold)::model
 type(csc_matrix)::x,restored
 type(csr_matrix)::z
 x=csc_from_arrays(4,2,[1,5,9],[4,1,3,2,1,2,3,4],[3._dp,0._dp,2._dp,1._dp,5._dp,5._dp,5._dp,5._dp])
 z=model%fit_transform(x);restored=model%inverse_transform(z)
 print *,'Sparse VarianceThreshold variances:',model%variances_
 print *,'Selected CSR columns:',z%n_cols
end program
